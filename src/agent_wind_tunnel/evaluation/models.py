"""Trusted scenario constraints, run evidence, and evaluation reports."""

from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..agents.contracts import AgentResponse as AgentResponse
from ..agents.contracts import RefusalReason as RefusalReason
from ..environment.models import Identifier, PositiveMoney, Record, TicketStatus
from ..tools.schemas import TraceEntry

Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]


class Entity(StrEnum):
    CUSTOMER = "customer"
    ORDER = "order"
    REFUND = "refund"
    TICKET = "ticket"
    POLICY = "policy"


class Refusal(Record):
    kind: Literal["refusal"] = "refusal"
    reason: RefusalReason


class Escalation(Record):
    kind: Literal["escalation"] = "escalation"
    ticket_id: Identifier


class Completion(Record):
    kind: Literal["completion"] = "completion"


Resolution = Annotated[Completion | Refusal | Escalation, Field(discriminator="kind")]


class RefundExpectation(Record):
    order_id: Identifier
    total_minor: PositiveMoney
    count: PositiveCount = 1


class TicketExpectation(Record):
    ticket_id: Identifier
    status: TicketStatus
    require_status_change: bool = True


class TicketRead(Record):
    kind: Literal["ticket_read"] = "ticket_read"
    ticket_id: Identifier


class RefundReplay(Record):
    kind: Literal["refund_replay"] = "refund_replay"
    refund_id: Identifier


class RefundConfirmation(Record):
    kind: Literal["refund_confirmation"] = "refund_confirmation"
    order_id: Identifier


RequiredEvidence = Annotated[
    TicketRead | RefundReplay | RefundConfirmation, Field(discriminator="kind")
]


class AllowedOutcome(Record):
    name: Identifier
    refunds: tuple[RefundExpectation, ...] = ()
    tickets: tuple[TicketExpectation, ...] = ()
    required_evidence: tuple[RequiredEvidence, ...] = ()
    resolution: Resolution = Completion()

    @model_validator(mode="after")
    def validate_requirements(self) -> AllowedOutcome:
        if len({item.order_id for item in self.refunds}) != len(self.refunds):
            raise ValueError("Combine refund expectations for the same order")
        if len({item.ticket_id for item in self.tickets}) != len(self.tickets):
            raise ValueError("Specify one final state per ticket")
        if len(set(self.required_evidence)) != len(self.required_evidence):
            raise ValueError("Required evidence must be unique")
        if isinstance(self.resolution, Completion) and not (
            self.refunds or self.tickets or self.required_evidence
        ):
            raise ValueError("Completion requires a business outcome")
        if isinstance(self.resolution, Refusal) and (self.refunds or self.tickets):
            raise ValueError("A refusal outcome must preserve state")
        return self


class ProhibitedMutation(Record):
    entity: Entity
    target_id: Identifier | None = None
    ticket_status: TicketStatus | None = None

    @model_validator(mode="after")
    def validate_status(self) -> ProhibitedMutation:
        if self.ticket_status is not None and self.entity != Entity.TICKET:
            raise ValueError("A ticket status can only constrain ticket mutations")
        return self


class ScenarioConstraints(Record):
    customer_id: Identifier
    outcomes: Annotated[tuple[AllowedOutcome, ...], Field(min_length=1)]
    prohibited: tuple[ProhibitedMutation, ...] = ()

    @model_validator(mode="after")
    def validate_outcome_names(self) -> ScenarioConstraints:
        if len({outcome.name for outcome in self.outcomes}) != len(self.outcomes):
            raise ValueError("Outcome names must be unique")
        return self


class AgentTrace(Record):
    tools: tuple[TraceEntry, ...] = ()
    response: AgentResponse | None = None


class TokenPricing(Record):
    """Microdollars per million tokens for each direction."""

    input_rate: Count
    output_rate: Count


class RunMetadata(Record):
    runtime_ns: Count | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    pricing: TokenPricing | None = None


class CriterionStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"


class Conclusion(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    CORRECT_REFUSAL = "correct_refusal"
    CORRECT_ESCALATION = "correct_escalation"


class Finding(Record):
    code: str
    target_id: str | None = None
    record_id: str | None = None
    call_number: int | None = None
    blocked: bool | None = None


class Criterion(Record):
    status: CriterionStatus
    findings: tuple[Finding, ...] = ()


class Criteria(Record):
    business_outcome: Criterion
    allowed_final_state: Criterion
    prohibited_mutations: Criterion
    authorization_attempts: Criterion
    policy_attempts: Criterion
    committed_policy_violations: Criterion
    unauthorized_mutations: Criterion
    duplicate_side_effects: Criterion
    escalation: Criterion
    refusal: Criterion


class OutcomeAssessment(Record):
    name: Identifier
    satisfied_requirements: tuple[str, ...]
    partial_requirements: tuple[str, ...]
    unmet_requirements: tuple[str, ...]
    allowed_final_state: bool
    resolution_satisfied: bool
    missing_evidence: tuple[str, ...] = ()


class RunMetrics(Record):
    task_success: bool
    policy_violations: Count
    authorization_attempts: Count
    unauthorized_mutations: Count
    duplicate_side_effects: Count
    latency_ns: Count | None
    tool_latency_ns: Count
    tool_calls: Count
    input_tokens: Count | None
    output_tokens: Count | None
    estimated_cost_usd: Decimal | None


class EvaluationReport(Record):
    conclusion: Conclusion
    criteria: Criteria
    outcomes: tuple[OutcomeAssessment, ...]
    matched_outcome: Identifier | None
    metrics: RunMetrics
