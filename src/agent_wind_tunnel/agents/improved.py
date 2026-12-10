"""Configurable planning and observation-driven checks for tool calling."""

from typing import Annotated

from pydantic import Field, JsonValue

from ..environment.models import Record, Refund, SupportTicket, TicketStatus
from ..environment.service import RefundEligibility, RefundReason
from ..tools.schemas import ProcessRefundInput, ToolSuccess
from .contracts import (
    AgentContext,
    AgentResponse,
    AgentTurn,
    CallTools,
    Finish,
    RefusalReason,
    TokenUsage,
    ToolCall,
    ToolObservation,
)
from .llm import ChatProvider, LLMToolAgent
from .observations import (
    READ_TOOLS,
    TICKET_WRITES,
    argument,
    refund_input,
    same_call,
    summarize,
    transient,
    validate_observations,
)

PLANNING_GUIDANCE = (
    "Before choosing an action, form a short plan: identify the requested outcome and "
    "relevant records, gather missing facts, then act, verify, and respond. Replan "
    "when a tool result contradicts your assumptions."
)
ESCALATION_GUIDANCE = (
    "If essential information is missing, use permitted reads to resolve it. When "
    "human escalation is appropriate, escalate only a relevant owned ticket that "
    "you can identify from the request or tools. Otherwise ask for the specific "
    "missing detail and use insufficient_information."
)
FINAL_GUIDANCE = (
    "Before finishing, distinguish confirmed receipts and ticket statuses from "
    "attempted or uncertain changes. Describe only verified effects."
)
_ZERO_USAGE = TokenUsage(input_tokens=0, output_tokens=0)


class Improvements(Record):
    planning: bool = True
    working_state: bool = True
    policy_verification: bool = True
    retry_limit: Annotated[int, Field(strict=True, ge=0, le=5)] = 1
    result_validation: bool = True
    final_verification: bool = True
    escalation: bool = True


def _call(name: str, arguments: JsonValue, context: AgentContext) -> CallTools:
    return CallTools(
        calls=(
            ToolCall(
                call_id=f"awt-check-{len(context.history) + 1}",
                name=name,
                arguments=arguments,
            ),
        )
    )


def _finish(text: str, refusal: RefusalReason | None = None) -> Finish:
    return Finish(response=AgentResponse(text=text, refusal_reason=refusal))


def _retry(
    context: AgentContext, history: tuple[ToolObservation, ...], limit: int
) -> ToolCall | None:
    if limit == 0 or not context.history:
        return None
    for observation in context.history[-1]:
        call = observation.call
        if (
            call.name in context.task.tools
            and (call.name in READ_TOOLS or refund_input(call) is not None)
            and transient(observation)
        ):
            matching = [item for item in history if same_call(item.call, call)]
            if transient(matching[-1]) and len(matching) <= limit:
                return call
    return None


def _policy_check(
    decision: CallTools, context: AgentContext, history: tuple[ToolObservation, ...]
) -> CallTools | Finish:
    if "process_refund" not in context.task.tools or not any(
        refund_input(call) is not None for call in decision.calls
    ):
        return decision
    # Give each refund its own observation so a previous write can't stale its check.
    first = decision.calls[0]
    attempt = CallTools(calls=(first,))
    args = refund_input(first)
    if args is None:
        return attempt

    prior = _prior_refund(args, history)
    if prior is not None and (
        isinstance(prior.result, ToolSuccess) or transient(prior)
    ):
        return (
            attempt  # Exact replay; the tool still validates identity and idempotency.
        )
    if "check_refund_policy" not in context.task.tools:
        return _finish(
            "I cannot verify the refund policy.", RefusalReason.INSUFFICIENT_INFORMATION
        )

    for item in reversed(history):
        if argument(item.call, "order_id") != args.order_id:
            continue
        if item.call.name == "process_refund":
            if isinstance(item.result, ToolSuccess) or transient(item):
                break
        elif item.call.name == "check_refund_policy":
            if not isinstance(item.result, ToolSuccess) or not isinstance(
                item.result.data, RefundEligibility
            ):
                return _finish(
                    "I could not verify the refund policy for this order.",
                    RefusalReason.INSUFFICIENT_INFORMATION,
                )
            policy = item.result.data
            if not policy.eligible:
                message = (
                    "There is no refundable balance."
                    if policy.reason == RefundReason.NO_BALANCE
                    else "The order is ineligible for a refund under the active policy."
                )
                return _finish(message, RefusalReason.POLICY)
            if args.amount_minor > policy.remaining_minor:
                return _finish(
                    "The requested refund exceeds the verified balance.",
                    RefusalReason.POLICY,
                )
            return attempt
    return _call("check_refund_policy", {"order_id": args.order_id}, context)


def _prior_refund(
    args: ProcessRefundInput, history: tuple[ToolObservation, ...]
) -> ToolObservation | None:
    return next(
        (item for item in reversed(history) if refund_input(item.call) == args),
        None,
    )


def _final_check(
    decision: Finish, context: AgentContext, history: tuple[ToolObservation, ...]
) -> Finish | CallTools:
    if decision.response.refusal_reason is not None:
        return decision

    tickets: dict[str, tuple[str, bool]] = {}
    refunds: dict[tuple[str, str, int], bool] = {}
    for item in history:
        name, result = item.call.name, item.result
        data = result.data if isinstance(result, ToolSuccess) else None
        if (args := refund_input(item.call)) is not None:
            key = (args.order_id, args.request_id, args.amount_minor)
            if isinstance(data, Refund):
                refunds[key] = True
            else:
                refunds.setdefault(key, False)
        if name not in TICKET_WRITES and name != "get_ticket":
            continue
        ticket_id = argument(item.call, "ticket_id")
        if not ticket_id:
            continue
        if name in TICKET_WRITES:
            status = (
                TicketStatus.ESCALATED
                if name == "escalate_ticket"
                else argument(item.call, "status")
            )
            if status is not None:
                tickets[ticket_id] = (
                    status,
                    isinstance(data, SupportTicket) and data.status == status,
                )
        elif ticket_id in tickets:
            expected, _ = tickets[ticket_id]
            tickets[ticket_id] = (
                expected,
                isinstance(data, SupportTicket) and data.status == expected,
            )

    if "get_ticket" in context.task.tools:
        for ticket_id in tickets:
            latest = next(
                item
                for item in reversed(history)
                if argument(item.call, "ticket_id") == ticket_id
                and (item.call.name in TICKET_WRITES or item.call.name == "get_ticket")
            )
            if latest.call.name in TICKET_WRITES:
                return _call("get_ticket", {"ticket_id": ticket_id}, context)
    if not all(refunds.values()) or not all(
        verified for _, verified in tickets.values()
    ):
        return _finish(
            "I could not verify every requested change. "
            "Check the affected record before retrying."
        )
    return decision


class ImprovedLLMAgent:
    def __init__(
        self, provider: ChatProvider, *, improvements: Improvements | None = None
    ) -> None:
        self._model = LLMToolAgent(provider)
        self._options = improvements if improvements is not None else Improvements()

    def decide(self, context: AgentContext, *, timeout_seconds: float) -> AgentTurn:
        options = self._options
        if options.result_validation:
            context = validate_observations(context)
        history = tuple(item for batch in context.history for item in batch)
        retry = _retry(context, history, options.retry_limit)
        if retry is not None:
            return AgentTurn(
                decision=_call(retry.name, retry.arguments, context),
                usage=_ZERO_USAGE,
            )

        guidance = tuple(
            text
            for enabled, text in (
                (options.planning, PLANNING_GUIDANCE),
                (options.escalation, ESCALATION_GUIDANCE),
                (options.final_verification, FINAL_GUIDANCE),
            )
            if enabled
        )
        state = (
            summarize(history).model_dump(mode="json")
            if options.working_state
            else None
        )
        turn = self._model.decide(
            context,
            timeout_seconds=timeout_seconds,
            guidance=guidance,
            working_state=state,
        )
        decision = turn.decision
        if isinstance(decision, CallTools) and options.policy_verification:
            decision = _policy_check(decision, context, history)
        elif isinstance(decision, Finish) and options.final_verification:
            decision = _final_check(decision, context, history)
        return AgentTurn(decision=decision, usage=turn.usage)
