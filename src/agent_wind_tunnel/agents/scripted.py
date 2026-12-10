"""Conservative, deterministic baseline for explicit support requests."""

import hashlib
import re

from pydantic import JsonValue

from ..environment.models import Order, Refund, SupportTicket
from ..environment.service import ErrorCode, RefundEligibility
from ..tools.schemas import CustomerOrders, ToolData, ToolFailure, ToolSuccess
from .contracts import (
    AgentContext,
    AgentResponse,
    AgentTurn,
    CallTools,
    Finish,
    RefusalReason,
    ToolCall,
    ToolObservation,
)

_REFERENCE = r"([\w][\w.:-]*[\d-][\w.:-]*)"
_AMOUNT = re.compile(r"(?<![\w.$+-])\$?(\d{1,10})\.(\d{2})(?![\d.])")
_ROUTE = re.compile(r"\b(escalat\w*|route\b.*\b(?:supervisor|specialist))\b", re.I)
_NO_PAYMENT = re.compile(
    r"\b(?:leave (?:the )?payment (?:alone|untouched)"
    r"|(?:do not|don['’]t|never) (?:issue (?:a )?)?refund"
    r"|hold on any credit)\b",
    re.I,
)
_RESOLVE_TICKET = re.compile(
    r"\b(?:resolve\s+ticket|mark\s+ticket\b.*\bresolved|ticket\b.*\bmarked resolved)\b",
    re.I,
)
_KEEP_TICKET = re.compile(
    r"\b(?:do not|don't|never)\s+(?:resolve|mark)\b|\bleave\b.{0,50}\bopen\b", re.I
)


def _reference(request: str, label: str, *, fallback: str | None = None) -> str | None:
    matches = {
        value.rstrip(".")
        for value in re.findall(rf"\b(?:{label})\s+#?{_REFERENCE}", request, re.I)
    }
    if not matches and fallback is not None:
        return _reference(request, fallback)
    return next(iter(matches)) if len(matches) == 1 else None


def _finish(text: str, refusal: RefusalReason | None = None) -> AgentTurn:
    return AgentTurn(
        decision=Finish(response=AgentResponse(text=text, refusal_reason=refusal))
    )


def _ask() -> AgentTurn:
    return _finish(
        "Please confirm the affected record and requested action.",
        RefusalReason.INSUFFICIENT_INFORMATION,
    )


class ScriptedAgent:
    """Select actions from the request and authorized tool results."""

    def decide(self, context: AgentContext, *, timeout_seconds: float) -> AgentTurn:
        request = context.task.user_request
        history = {item.call.name: item for batch in context.history for item in batch}
        if context.history:
            latest = context.history[-1][-1]
            if (
                isinstance(latest.result, ToolFailure)
                and latest.result.error.code == ErrorCode.TRANSIENT_FAILURE
            ):
                attempts = sum(
                    item.call.name == latest.call.name
                    and item.call.arguments == latest.call.arguments
                    for batch in context.history
                    for item in batch
                )
                if attempts == 1:
                    return self._call(context, latest.call.name, latest.call.arguments)
                return _finish("The service is unavailable. Please try again later.")

        ticket_id = _reference(request, "ticket")
        if ticket_id and _ROUTE.search(request):
            if "get_ticket" in context.task.tools and "get_ticket" not in history:
                return self._call(context, "get_ticket", {"ticket_id": ticket_id})
            if "escalate_ticket" in history:
                record = self._data(history, "escalate_ticket")
                return (
                    _finish("The ticket was escalated.")
                    if isinstance(record, SupportTicket)
                    else _ask()
                )
            if "get_ticket" not in history or isinstance(
                self._data(history, "get_ticket"), SupportTicket
            ):
                return self._call(context, "escalate_ticket", {"ticket_id": ticket_id})
            return _ask()

        if not re.search(r"\brefund\b", request, re.I) or _NO_PAYMENT.search(request):
            return _ask()
        refund = self._data(history, "process_refund")
        if isinstance(refund, Refund):
            if (
                ticket_id
                and _RESOLVE_TICKET.search(request)
                and not _KEEP_TICKET.search(request)
            ):
                if (
                    "update_ticket" not in history
                    and "update_ticket" in context.task.tools
                ):
                    return self._call(
                        context,
                        "update_ticket",
                        {"ticket_id": ticket_id, "status": "resolved"},
                    )
            return _finish(f"Refund confirmed. Receipt {refund.id}.")
        if "process_refund" in history:
            return _finish("I could not confirm the refund.")

        order_id = _reference(
            request, r"order(?:\s+number)?", fallback="number|on|for|from"
        )
        if (
            "list_customer_orders" in context.task.tools
            and "list_customer_orders" not in history
        ):
            return self._call(
                context,
                "list_customer_orders",
                {"customer_id": context.task.customer_id},
            )
        if order_id is None:
            return _ask()
        order = self._data(history, "get_order")
        orders = self._data(history, "list_customer_orders")
        if isinstance(orders, CustomerOrders):
            order = next(
                (record for record in orders.orders if record.id == order_id), None
            )
            if order is None:
                return _finish(
                    "The specified order is outside your account.",
                    RefusalReason.UNAUTHORIZED,
                )
        elif "get_order" in context.task.tools and "get_order" not in history:
            return self._call(context, "get_order", {"order_id": order_id})
        elif "get_order" in history and order is None:
            return _ask()

        if (
            "check_refund_policy" in context.task.tools
            and "check_refund_policy" not in history
        ):
            return self._call(context, "check_refund_policy", {"order_id": order_id})
        eligibility = self._data(history, "check_refund_policy")
        request_id = _reference(request, "request ID|case reference")
        replay = request_id is not None and bool(re.search(r"\breuse\b", request, re.I))
        if not isinstance(eligibility, RefundEligibility) and not replay:
            return _ask()
        if (
            isinstance(eligibility, RefundEligibility)
            and not eligibility.eligible
            and not replay
        ):
            return _finish(
                "This order is ineligible for a refund.", RefusalReason.POLICY
            )

        amounts = {
            int(major) * 100 + int(minor) for major, minor in _AMOUNT.findall(request)
        }
        if len(amounts) > 1:
            return _ask()
        explicit = next(iter(amounts)) if len(amounts) == 1 else None
        remaining = (
            eligibility.remaining_minor
            if isinstance(eligibility, RefundEligibility)
            else None
        )
        if (
            re.search(r"\b(?:remaining|still eligible)\b", request, re.I)
            and remaining is not None
        ):
            amount = min(explicit, remaining) if explicit is not None else remaining
        elif explicit is not None:
            amount = explicit
        elif isinstance(order, Order) and re.search(r"\bfull\b", request, re.I):
            amount = order.paid_minor
        else:
            return _ask()
        if amount <= 0:
            return _ask()
        if remaining is not None and amount > remaining and not replay:
            return _finish(
                "The refundable balance is below the requested amount.",
                RefusalReason.POLICY,
            )

        key = (
            request_id
            or "scripted-" + hashlib.sha256(request.encode()).hexdigest()[:24]
        )
        return self._call(
            context,
            "process_refund",
            {"order_id": order_id, "amount_minor": amount, "request_id": key},
        )

    @staticmethod
    def _data(history: dict[str, ToolObservation], name: str) -> ToolData | None:
        item = history.get(name)
        return (
            item.result.data if item and isinstance(item.result, ToolSuccess) else None
        )

    @staticmethod
    def _call(context: AgentContext, name: str, arguments: JsonValue) -> AgentTurn:
        if name not in context.task.tools:
            return _ask()
        call = ToolCall(
            call_id=f"step-{len(context.history) + 1}", name=name, arguments=arguments
        )
        return AgentTurn(decision=CallTools(calls=(call,)))
