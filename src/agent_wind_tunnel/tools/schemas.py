"""Agent-facing argument and result contracts."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from ..environment.models import (
    Customer,
    Identifier,
    Order,
    PositiveMoney,
    Record,
    Refund,
    SupportTicket,
    TicketStatus,
    Timestamp,
)
from ..environment.service import ErrorCode, RefundEligibility, StateMutation

ToolName = Literal[
    "get_customer",
    "get_order",
    "list_customer_orders",
    "check_refund_policy",
    "process_refund",
    "get_ticket",
    "update_ticket",
    "escalate_ticket",
]


class CustomerInput(Record):
    customer_id: Identifier


class OrderInput(Record):
    order_id: Identifier


class ProcessRefundInput(OrderInput):
    amount_minor: PositiveMoney
    request_id: Identifier


class TicketInput(Record):
    ticket_id: Identifier


class UpdateTicketInput(TicketInput):
    status: TicketStatus


class CustomerOrders(Record):
    orders: tuple[Order, ...]


type ToolData = (
    Customer | Order | CustomerOrders | RefundEligibility | Refund | SupportTicket
)


class ArgumentIssue(Record):
    path: tuple[str | int, ...]
    message: str


class ToolError(Record):
    code: ErrorCode
    message: str
    retryable: bool = False
    issues: tuple[ArgumentIssue, ...] = ()


class ToolSuccess[T](Record):
    ok: Literal[True] = True
    data: T


class ToolFailure(Record):
    ok: Literal[False] = False
    error: ToolError


type ToolResult = Annotated[
    ToolSuccess[ToolData] | ToolFailure, Field(discriminator="ok")
]


class TraceEntry(Record):
    tool: str
    attempt: int
    arguments: JsonValue
    result: ToolResult
    timestamp: Timestamp
    duration_ns: int
    mutation: StateMutation | None = None
