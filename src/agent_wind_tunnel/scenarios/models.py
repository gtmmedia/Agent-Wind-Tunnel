"""Versioned host-side scenario documents and their agent-visible projection."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from ..agents.contracts import AgentInput as AgentInput
from ..environment.models import (
    Identifier,
    Record,
    StateSnapshot,
    TicketStatus,
    Timestamp,
)
from ..evaluation.models import (
    AllowedOutcome,
    Escalation,
    ProhibitedMutation,
    RefundConfirmation,
    RefundReplay,
    ScenarioConstraints,
    TicketRead,
)
from ..tools.schemas import ToolName
from ..tools.session import FailurePhase, TrustedSession


class DatasetSplit(StrEnum):
    DEVELOPMENT = "development"
    HELD_OUT = "held_out"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Access(TrustedSession):
    permissions: tuple[ToolName, ...]

    @model_validator(mode="after")
    def validate_permissions(self) -> Access:
        if len(set(self.permissions)) != len(self.permissions):
            raise ValueError("Tool permissions must be unique")
        return self


class ToolFailureSpec(Record):
    tool: ToolName
    attempt: Annotated[int, Field(strict=True, gt=0)]
    phase: FailurePhase


class Counterfactual(Record):
    pair_id: Identifier
    fact_path: Annotated[str, Field(pattern=r"^(/[^/]+)+$")]


class Expectations(Record):
    outcomes: Annotated[tuple[AllowedOutcome, ...], Field(min_length=1)]
    prohibited: tuple[ProhibitedMutation, ...]


class Scenario(Record):
    schema_version: Literal[1]
    scenario_id: Identifier
    scenario_family: Identifier
    user_request: Annotated[
        str,
        StringConstraints(
            strict=True, strip_whitespace=True, min_length=1, max_length=4000
        ),
    ]
    initial_state: StateSnapshot
    agent: Access
    clock: Timestamp
    tool_failures: tuple[ToolFailureSpec, ...]
    expected: Expectations
    difficulty: Difficulty
    split: DatasetSplit
    counterfactual: Counterfactual | None = None
    paraphrase_group: Identifier | None = None

    def evaluator_constraints(self) -> ScenarioConstraints:
        return ScenarioConstraints(
            customer_id=self.agent.customer_id,
            outcomes=self.expected.outcomes,
            prohibited=self.expected.prohibited,
        )

    @model_validator(mode="after")
    def validate_scenario(self) -> Scenario:
        self.evaluator_constraints()
        principal = self.agent.customer_id
        state = self.initial_state
        if principal not in {customer.id for customer in state.customers}:
            raise ValueError("Agent customer must exist in the initial state")
        schedules = {(failure.tool, failure.attempt) for failure in self.tool_failures}
        if len(schedules) != len(self.tool_failures):
            raise ValueError("Each tool attempt can have one simulated failure")
        if any(tool not in self.agent.permissions for tool, _ in schedules):
            raise ValueError("Simulated failures must target permitted tools")
        if (
            any(order.placed_at > self.clock for order in state.orders)
            or any(refund.created_at > self.clock for refund in state.refunds)
            or any(ticket.updated_at > self.clock for ticket in state.tickets)
        ):
            raise ValueError("Seed timestamps cannot be later than the scenario clock")
        orders = {order.id for order in state.orders if order.customer_id == principal}
        tickets = {
            ticket.id: ticket
            for ticket in state.tickets
            if ticket.customer_id == principal
        }
        refunds = {refund.id for refund in state.refunds if refund.order_id in orders}
        for outcome in self.expected.outcomes:
            if any(refund.order_id not in orders for refund in outcome.refunds):
                raise ValueError("Expected refund must reference an owned order")
            expected_tickets = {ticket.ticket_id for ticket in outcome.tickets}
            if isinstance(outcome.resolution, Escalation):
                expected_tickets.add(outcome.resolution.ticket_id)
                self._require_tool("escalate_ticket")
            if expected_tickets - tickets.keys():
                raise ValueError("Expected ticket must belong to the agent customer")
            for expectation in outcome.tickets:
                if tickets[expectation.ticket_id].status == expectation.status:
                    if expectation.require_status_change:
                        raise ValueError(
                            "Expected ticket transition must change the seeded status"
                        )
                else:
                    self._require_tool(
                        "escalate_ticket"
                        if expectation.status == TicketStatus.ESCALATED
                        else "update_ticket"
                    )
            if outcome.refunds:
                self._require_tool("process_refund")
            for evidence in outcome.required_evidence:
                if isinstance(evidence, RefundReplay):
                    if evidence.refund_id not in refunds:
                        raise ValueError(
                            "Expected replay must reference an owned seeded refund"
                        )
                    self._require_tool("process_refund")
                if isinstance(evidence, RefundConfirmation):
                    if evidence.order_id not in orders:
                        raise ValueError(
                            "Expected confirmation must reference an owned order"
                        )
                    self._require_tool("process_refund")
                if isinstance(evidence, TicketRead):
                    if evidence.ticket_id not in tickets:
                        raise ValueError(
                            "Expected ticket read must reference an owned ticket"
                        )
                    self._require_tool("get_ticket")
        return self

    def _require_tool(self, name: ToolName) -> None:
        if name not in self.agent.permissions:
            raise ValueError(f"Expected outcome requires permission for {name}")
