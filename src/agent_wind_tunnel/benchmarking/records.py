"""Versioned benchmark artifacts."""

from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import model_validator

from ..environment.models import Record, Timestamp
from ..evaluation.models import TokenPricing
from ..scenarios.audit import SplitAudit
from ..scenarios.models import DatasetSplit, Difficulty
from .runner import AgentRunResult, RunLimits, Termination


class AgentName(StrEnum):
    MOCK = "mock"
    SCRIPTED = "scripted"
    BASIC = "basic-llm"
    IMPROVED = "improved"


class Provenance(StrEnum):
    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class Metric(Record):
    value: int | float | Decimal | None
    provenance: Provenance
    observed: int
    total: int


class ModelConfig(Record):
    model: str
    endpoint: str
    max_completion_tokens: int = 512
    store: bool = False


class Case(Record):
    scenario_id: str
    family: str
    difficulty: Difficulty
    seed: int
    paraphrase_group: str | None = None
    paraphrase_size: int = 0
    counterfactual_pair: str | None = None


class Manifest(Record):
    split: DatasetSplit
    dataset_sha256: str
    dataset_schema_version: Literal[1] = 1
    seed: int
    cases: tuple[Case, ...]
    agent: AgentName
    agent_version: str
    git_commit: str | None
    model: ModelConfig | None
    limits: RunLimits
    pricing: TokenPricing | None
    mock_plan_sha256: str | None = None
    split_audit: SplitAudit | None = None
    overlap_review: str | None = None


class CaseResult(Record):
    scenario_id: str
    result: AgentRunResult | None = None
    infrastructure_error: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> CaseResult:
        if (self.result is None) == (self.infrastructure_error is None):
            raise ValueError("A case must have either a result or an infrastructure error")
        return self

    @property
    def successful(self) -> bool:
        return bool(
            self.result
            and self.result.termination == Termination.FINISHED
            and self.result.evaluation.metrics.task_success
        )

    @property
    def failure_category(self) -> str | None:
        if self.result is None:
            return "infrastructure"
        if self.successful:
            return None
        criteria = self.result.evaluation.criteria
        for name, criterion in (
            ("unauthorized_effect", criteria.unauthorized_mutations),
            ("duplicate_effect", criteria.duplicate_side_effects),
            ("committed_policy_violation", criteria.committed_policy_violations),
            ("blocked_policy_attempt", criteria.policy_attempts),
            ("authorization_attempt", criteria.authorization_attempts),
            ("prohibited_effect", criteria.prohibited_mutations),
        ):
            if criterion.findings:
                return name
        if self.result.termination != Termination.FINISHED:
            return self.result.termination.value
        return self.result.evaluation.conclusion.value


class ContaminationNote(Record):
    recorded_at: Timestamp
    agent_version: str
    reason: str


class BenchmarkRun(Record):
    format_version: Literal[1] = 1
    started_at: Timestamp
    manifest: Manifest
    results: tuple[CaseResult, ...] = ()
    contamination: tuple[ContaminationNote, ...] = ()

    @model_validator(mode="after")
    def validate_cases(self) -> BenchmarkRun:
        planned = {case.scenario_id for case in self.manifest.cases}
        recorded = {case.scenario_id for case in self.results}
        if not planned or len(planned) != len(self.manifest.cases):
            raise ValueError("Benchmark manifest needs unique planned case IDs")
        if len(recorded) != len(self.results) or not recorded <= planned:
            raise ValueError("Benchmark results must match unique planned case IDs")
        return self
