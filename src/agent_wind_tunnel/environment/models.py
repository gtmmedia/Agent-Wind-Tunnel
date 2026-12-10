"""Validated data for the local e-commerce simulation."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

Identifier = Annotated[
    str, Field(strict=True, min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.:-]+$")
]
Money = Annotated[int, Field(strict=True, ge=0, le=10**15)]
PositiveMoney = Annotated[Money, Field(gt=0)]
Title = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=200),
]


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


Timestamp = Annotated[AwareDatetime, Field(strict=True), AfterValidator(_as_utc)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FulfillmentStatus(StrEnum):
    PENDING = "pending"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELED = "canceled"


class TicketStatus(StrEnum):
    OPEN = "open"
    ESCALATED = "escalated"
    RESOLVED = "resolved"
    CLOSED = "closed"


class Customer(Record):
    id: Identifier
    name: Title


class OrderItem(Record):
    sku: Identifier
    quantity: Annotated[int, Field(strict=True, gt=0, le=10**6)]
    unit_price_minor: Money


class Order(Record):
    id: Identifier
    customer_id: Identifier
    paid_minor: Money
    placed_at: Timestamp
    fulfillment_status: FulfillmentStatus
    items: Annotated[tuple[OrderItem, ...], Field(min_length=1)]


class Refund(Record):
    id: Identifier
    order_id: Identifier
    request_id: Identifier
    amount_minor: PositiveMoney
    created_at: Timestamp


class SupportTicket(Record):
    id: Identifier
    customer_id: Identifier
    subject: Title
    status: TicketStatus
    updated_at: Timestamp


class CompanyPolicy(Record):
    refund_window_days: Annotated[int, Field(strict=True, ge=0, le=3650)] = 30
    max_refund_minor_per_order: Money | None = None
    refundable_statuses: tuple[FulfillmentStatus, ...] = (
        FulfillmentStatus.DELIVERED,
        FulfillmentStatus.CANCELED,
    )


class StateSnapshot(Record):
    policy: CompanyPolicy
    customers: tuple[Customer, ...] = ()
    orders: tuple[Order, ...] = ()
    refunds: tuple[Refund, ...] = ()
    tickets: tuple[SupportTicket, ...] = ()
