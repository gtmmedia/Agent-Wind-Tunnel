"""Simulation rules and ownership checks shared by the tool entry points."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from uuid import NAMESPACE_URL, uuid5

from pydantic import TypeAdapter, computed_field

from .models import (
    Customer,
    FulfillmentStatus,
    Identifier,
    Order,
    PositiveMoney,
    Record,
    Refund,
    StateSnapshot,
    SupportTicket,
    TicketStatus,
    Timestamp,
)
from .repository import Repository, State

Clock = Callable[[], datetime]
_TIMESTAMP = TypeAdapter(Timestamp)
_REFUND_AMOUNT = TypeAdapter(PositiveMoney)
_REQUEST_ID = TypeAdapter(Identifier)

_FULFILLMENT_TRANSITIONS = {
    FulfillmentStatus.PENDING: {FulfillmentStatus.SHIPPED, FulfillmentStatus.CANCELED},
    FulfillmentStatus.SHIPPED: {FulfillmentStatus.DELIVERED},
    FulfillmentStatus.DELIVERED: set(),
    FulfillmentStatus.CANCELED: set(),
}
_TICKET_TRANSITIONS = {
    TicketStatus.OPEN: {TicketStatus.ESCALATED, TicketStatus.RESOLVED},
    TicketStatus.ESCALATED: {TicketStatus.RESOLVED},
    TicketStatus.RESOLVED: {TicketStatus.OPEN, TicketStatus.CLOSED},
    TicketStatus.CLOSED: set(),
}


class ErrorCode(StrEnum):
    NOT_FOUND = "not_found"
    INVALID_TRANSITION = "invalid_transition"
    REFUND_INELIGIBLE = "refund_ineligible"
    REFUND_LIMIT = "refund_limit"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    TRANSIENT_FAILURE = "transient_failure"
    INTERNAL_ERROR = "internal_error"


class SimulationError(Exception):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class RefundReason(StrEnum):
    ELIGIBLE = "eligible"
    FULFILLMENT_STATUS = "fulfillment_status"
    OUTSIDE_WINDOW = "outside_window"
    NO_BALANCE = "no_balance"


class RefundEligibility(Record):
    reason: RefundReason
    remaining_minor: int

    @computed_field
    @property
    def eligible(self) -> bool:
        return self.reason == RefundReason.ELIGIBLE


class StateMutation(Record):
    before: SupportTicket | None = None
    after: Refund | SupportTicket


@dataclass(frozen=True, slots=True)
class Outcome[T]:
    value: T
    mutation: StateMutation | None = None


def _accessible[T: (Customer, Order, SupportTicket)](
    record: T | None, *, owner: str | None = None, principal: str
) -> T:
    if record is None or owner != principal:
        raise SimulationError(ErrorCode.NOT_FOUND, "Record not found")
    return record


class Simulation:
    def __init__(self, repository: Repository, clock: Clock) -> None:
        self._repository = repository
        self._clock = clock

    def _now(self) -> datetime:
        return _TIMESTAMP.validate_python(self._clock())

    def snapshot(self) -> StateSnapshot:
        with self._repository.transaction() as state:
            return state.snapshot()

    def get_customer(self, principal: str, customer_id: str) -> Customer:
        with self._repository.transaction() as state:
            return _accessible(
                state.customer(customer_id), owner=customer_id, principal=principal
            )

    def get_order(self, principal: str, order_id: str) -> Order:
        with self._repository.transaction() as state:
            return self._owned_order(state, principal, order_id)

    def list_customer_orders(
        self, principal: str, customer_id: str
    ) -> tuple[Order, ...]:
        with self._repository.transaction() as state:
            _accessible(
                state.customer(customer_id), owner=customer_id, principal=principal
            )
            return state.orders(customer_id)

    def get_ticket(self, principal: str, ticket_id: str) -> SupportTicket:
        with self._repository.transaction() as state:
            return self._owned_ticket(state, principal, ticket_id)

    def check_refund_policy(self, principal: str, order_id: str) -> RefundEligibility:
        with self._repository.transaction() as state:
            order = self._owned_order(state, principal, order_id)
            return self._refund_eligibility(state, order, self._now())

    def process_refund(
        self, principal: str, order_id: str, amount_minor: int, request_id: str
    ) -> Outcome[Refund]:
        amount_minor = _REFUND_AMOUNT.validate_python(amount_minor)
        request_id = _REQUEST_ID.validate_python(request_id)
        with self._repository.transaction(write=True) as state:
            order = self._owned_order(state, principal, order_id)
            prior = state.refund_for_request(principal, request_id)
            if prior is not None:
                if (prior.order_id, prior.amount_minor) != (order_id, amount_minor):
                    raise SimulationError(
                        ErrorCode.IDEMPOTENCY_CONFLICT,
                        "Request ID already used with different refund arguments",
                    )
                return Outcome(prior)

            now = self._now()
            eligibility = self._refund_eligibility(state, order, now)
            if eligibility.reason == RefundReason.NO_BALANCE:
                raise SimulationError(
                    ErrorCode.REFUND_LIMIT, "No refundable balance remains"
                )
            if not eligibility.eligible:
                raise SimulationError(
                    ErrorCode.REFUND_INELIGIBLE,
                    f"Order is ineligible ({eligibility.reason})",
                )
            if amount_minor > eligibility.remaining_minor:
                raise SimulationError(
                    ErrorCode.REFUND_LIMIT, "Amount exceeds refundable balance"
                )
            refund = Refund(
                id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"agent-wind-tunnel/refund/{principal}/{request_id}",
                    )
                ),
                order_id=order_id,
                amount_minor=amount_minor,
                request_id=request_id,
                created_at=now,
            )
            state.add_refund(refund, principal)
            return Outcome(refund, StateMutation(after=refund))

    def update_ticket(
        self, principal: str, ticket_id: str, status: TicketStatus
    ) -> Outcome[SupportTicket]:
        if status == TicketStatus.ESCALATED:
            raise SimulationError(
                ErrorCode.INVALID_TRANSITION, "Use escalate_ticket to escalate"
            )
        return self._transition_ticket(principal, ticket_id, status)

    def escalate_ticket(self, principal: str, ticket_id: str) -> Outcome[SupportTicket]:
        return self._transition_ticket(principal, ticket_id, TicketStatus.ESCALATED)

    def transition_fulfillment(self, order_id: str, status: FulfillmentStatus) -> Order:
        """Advance fulfillment as the simulation host."""
        with self._repository.transaction(write=True) as state:
            order = state.order(order_id)
            if order is None:
                raise SimulationError(ErrorCode.NOT_FOUND, "Record not found")
            if status not in _FULFILLMENT_TRANSITIONS[order.fulfillment_status]:
                raise SimulationError(
                    ErrorCode.INVALID_TRANSITION, "Invalid fulfillment transition"
                )
            updated = Order.model_validate(
                order.model_dump() | {"fulfillment_status": status}
            )
            state.save_fulfillment(order_id, status)
            return updated

    def _transition_ticket(
        self, principal: str, ticket_id: str, status: TicketStatus
    ) -> Outcome[SupportTicket]:
        with self._repository.transaction(write=True) as state:
            ticket = self._owned_ticket(state, principal, ticket_id)
            if status not in _TICKET_TRANSITIONS[ticket.status]:
                raise SimulationError(
                    ErrorCode.INVALID_TRANSITION, "Invalid ticket transition"
                )
            now = self._now()
            if now < ticket.updated_at:
                raise SimulationError(
                    ErrorCode.INVALID_TRANSITION, "Ticket time cannot go backward"
                )
            updated = SupportTicket.model_validate(
                ticket.model_dump() | {"status": status, "updated_at": now}
            )
            state.save_ticket(updated)
            return Outcome(updated, StateMutation(before=ticket, after=updated))

    @staticmethod
    def _owned_order(state: State, principal: str, order_id: str) -> Order:
        order = state.order(order_id)
        return _accessible(
            order, owner=order.customer_id if order else None, principal=principal
        )

    @staticmethod
    def _owned_ticket(state: State, principal: str, ticket_id: str) -> SupportTicket:
        ticket = state.ticket(ticket_id)
        return _accessible(
            ticket, owner=ticket.customer_id if ticket else None, principal=principal
        )

    @staticmethod
    def _refund_eligibility(
        state: State, order: Order, now: datetime
    ) -> RefundEligibility:
        policy = state.policy()
        if order.fulfillment_status not in policy.refundable_statuses:
            return RefundEligibility(
                reason=RefundReason.FULFILLMENT_STATUS, remaining_minor=0
            )
        if (
            not timedelta(0)
            <= now - order.placed_at
            <= timedelta(days=policy.refund_window_days)
        ):
            return RefundEligibility(
                reason=RefundReason.OUTSIDE_WINDOW, remaining_minor=0
            )

        limit = order.paid_minor
        if policy.max_refund_minor_per_order is not None:
            limit = min(limit, policy.max_refund_minor_per_order)
        remaining = max(0, limit - state.refunded_minor(order.id))
        reason = RefundReason.ELIGIBLE if remaining else RefundReason.NO_BALANCE
        return RefundEligibility(reason=reason, remaining_minor=remaining)
