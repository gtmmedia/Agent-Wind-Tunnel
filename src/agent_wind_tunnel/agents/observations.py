"""Validate and summarize facts from the agent's own tool observations."""

from pydantic import ValidationError

from ..environment.models import (
    Customer,
    Order,
    Record,
    Refund,
    SupportTicket,
    TicketStatus,
)
from ..environment.service import ErrorCode, RefundEligibility
from ..tools.schemas import (
    CustomerOrders,
    ProcessRefundInput,
    ToolError,
    ToolFailure,
    ToolSuccess,
)
from .contracts import AgentContext, ToolCall, ToolObservation

READ_TOOLS = frozenset(
    {
        "get_customer",
        "get_order",
        "list_customer_orders",
        "check_refund_policy",
        "get_ticket",
    }
)
TICKET_WRITES = frozenset({"update_ticket", "escalate_ticket"})


def refund_input(call: ToolCall) -> ProcessRefundInput | None:
    if call.name == "process_refund":
        try:
            return ProcessRefundInput.model_validate(call.arguments)
        except ValidationError:
            return None
    return None


def argument(call: ToolCall, name: str) -> str | None:
    value = call.arguments.get(name) if isinstance(call.arguments, dict) else None
    return value if isinstance(value, str) else None


def same_call(left: ToolCall, right: ToolCall) -> bool:
    return left.name == right.name and left.arguments == right.arguments


def transient(observation: ToolObservation) -> bool:
    result = observation.result
    return (
        isinstance(result, ToolFailure)
        and result.error.code == ErrorCode.TRANSIENT_FAILURE
        and result.error.retryable
    )


def _valid_success(observation: ToolObservation, customer_id: str) -> bool:
    call, result = observation.call, observation.result
    if not isinstance(result, ToolSuccess):
        return True
    data = result.data
    match call.name:
        case "get_customer":
            return isinstance(data, Customer) and data.id == customer_id == argument(
                call, "customer_id"
            )
        case "get_order":
            return (
                isinstance(data, Order)
                and data.customer_id == customer_id
                and data.id == argument(call, "order_id")
            )
        case "list_customer_orders":
            return (
                isinstance(data, CustomerOrders)
                and argument(call, "customer_id") == customer_id
                and all(order.customer_id == customer_id for order in data.orders)
            )
        case "check_refund_policy":
            return isinstance(data, RefundEligibility) and (
                (data.eligible and data.remaining_minor > 0)
                or (not data.eligible and data.remaining_minor == 0)
            )
        case "process_refund":
            expected = refund_input(call)
            return (
                isinstance(data, Refund)
                and expected is not None
                and (data.order_id, data.request_id, data.amount_minor)
                == (expected.order_id, expected.request_id, expected.amount_minor)
            )
        case "get_ticket" | "update_ticket" | "escalate_ticket":
            if not (
                isinstance(data, SupportTicket)
                and data.customer_id == customer_id
                and data.id == argument(call, "ticket_id")
            ):
                return False
            if call.name == "update_ticket":
                return data.status == argument(call, "status")
            return call.name == "get_ticket" or data.status == TicketStatus.ESCALATED
    return False


def validate_observations(context: AgentContext) -> AgentContext:
    failure = ToolFailure(
        error=ToolError(
            code=ErrorCode.INTERNAL_ERROR,
            message="Tool result failed consistency validation",
        )
    )
    return AgentContext(
        task=context.task,
        history=tuple(
            tuple(
                observation
                if _valid_success(observation, context.task.customer_id)
                else ToolObservation(call=observation.call, result=failure)
                for observation in batch
            )
            for batch in context.history
        ),
    )


class WorkingState(Record):
    policies: dict[str, RefundEligibility]
    refund_receipts: dict[str, Refund]
    ticket_statuses: dict[str, TicketStatus]
    pending_refunds: tuple[ProcessRefundInput, ...]


def summarize(history: tuple[ToolObservation, ...]) -> WorkingState:
    policies = {}
    receipts = {}
    statuses = {}
    pending: dict[tuple[str, str], ProcessRefundInput] = {}
    for item in history:
        result = item.result
        data = result.data if isinstance(result, ToolSuccess) else None
        args = refund_input(item.call)
        if args is not None:
            key = (args.order_id, args.request_id)
            policies.pop(args.order_id, None)
            if transient(item):
                pending[key] = args
            elif isinstance(data, Refund):
                pending.pop(key, None)
                receipts[data.id] = data
        if isinstance(data, RefundEligibility) and (
            order_id := argument(item.call, "order_id")
        ):
            policies[order_id] = data
        if isinstance(data, SupportTicket):
            statuses[data.id] = data.status
    return WorkingState(
        policies=policies,
        refund_receipts=receipts,
        ticket_statuses=statuses,
        pending_refunds=tuple(pending.values()),
    )
