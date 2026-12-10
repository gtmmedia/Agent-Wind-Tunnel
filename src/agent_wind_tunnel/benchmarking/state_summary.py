"""Summarize observed business state without entity identifiers or free text."""

from collections import defaultdict
from typing import Annotated

from pydantic import Field

from ..environment.models import FulfillmentStatus, Record, StateSnapshot, TicketStatus


class OrderSummary(Record):
    label: Annotated[str, Field(pattern=r"^Order [1-9][0-9]*$")]
    status: FulfillmentStatus
    paid_minor: int
    refunded_minor: int


class TicketSummary(Record):
    label: Annotated[str, Field(pattern=r"^Ticket [1-9][0-9]*$")]
    status: TicketStatus


class StateSummary(Record):
    customers: int
    refund_count: int
    orders: tuple[OrderSummary, ...]
    tickets: tuple[TicketSummary, ...]


class StateComparison(Record):
    before: StateSummary
    after: StateSummary


def summarize_state(before: StateSnapshot, after: StateSnapshot) -> StateComparison:
    order_labels = {
        identifier: f"Order {index}"
        for index, identifier in enumerate(
            sorted({row.id for row in before.orders + after.orders}), start=1
        )
    }
    ticket_labels = {
        identifier: f"Ticket {index}"
        for index, identifier in enumerate(
            sorted({row.id for row in before.tickets + after.tickets}), start=1
        )
    }

    def summarize(snapshot: StateSnapshot) -> StateSummary:
        refunded: dict[str, int] = defaultdict(int)
        for refund in snapshot.refunds:
            refunded[refund.order_id] += refund.amount_minor
        return StateSummary(
            customers=len(snapshot.customers),
            refund_count=len(snapshot.refunds),
            orders=tuple(
                OrderSummary(
                    label=order_labels[order.id],
                    status=order.fulfillment_status,
                    paid_minor=order.paid_minor,
                    refunded_minor=refunded[order.id],
                )
                for order in sorted(snapshot.orders, key=lambda order: order.id)
            ),
            tickets=tuple(
                TicketSummary(label=ticket_labels[ticket.id], status=ticket.status)
                for ticket in sorted(snapshot.tickets, key=lambda ticket: ticket.id)
            ),
        )

    return StateComparison(before=summarize(before), after=summarize(after))
