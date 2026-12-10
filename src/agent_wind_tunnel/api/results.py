"""Allowlisted projections of development benchmark artifacts."""

from typing import Literal, get_args

from ..benchmarking.records import AgentName, BenchmarkRun, CaseResult
from ..benchmarking.report import Report, build_report
from ..benchmarking.state_summary import StateComparison
from ..environment.models import Record, Refund, SupportTicket, TicketStatus, Timestamp
from ..environment.service import ErrorCode
from ..tools.schemas import ToolFailure, ToolName, TraceEntry

_TOOL_NAMES = frozenset(get_args(ToolName))
type RunStatus = Literal["queued", "running", "completed", "interrupted", "failed"]


class RunOverview(Record):
    run_id: str
    agent: AgentName
    status: RunStatus
    started_at: Timestamp
    completed_cases: int
    scheduled_cases: int


class RunResults(Record):
    run: RunOverview
    report: Report


class TraceEvent(Record):
    step: int
    tool: str
    attempt: int
    timestamp: Timestamp
    duration_ns: int
    error_code: ErrorCode | None
    retryable: bool
    mutation: Literal["refund_created", "ticket_status_changed"] | None = None
    refund_amount_minor: int | None = None
    ticket_before: TicketStatus | None = None
    ticket_after: TicketStatus | None = None


class ScenarioTrace(Record):
    events: tuple[TraceEvent, ...]
    state: StateComparison | None
    state_source: Literal["recorded_snapshots", "recorded_mutations", "unavailable"]


def _event(step: int, entry: TraceEntry) -> TraceEvent:
    error = entry.result.error if isinstance(entry.result, ToolFailure) else None
    mutation = entry.mutation
    data = mutation.after if mutation is not None else None
    return TraceEvent(
        step=step,
        tool=entry.tool if entry.tool in _TOOL_NAMES else "unrecognized tool",
        attempt=entry.attempt,
        timestamp=entry.timestamp,
        duration_ns=entry.duration_ns,
        error_code=error.code if error else None,
        retryable=bool(error and error.retryable),
        mutation=(
            "refund_created"
            if isinstance(data, Refund)
            else "ticket_status_changed"
            if isinstance(data, SupportTicket)
            else None
        ),
        refund_amount_minor=data.amount_minor if isinstance(data, Refund) else None,
        ticket_before=mutation.before.status if mutation and mutation.before else None,
        ticket_after=data.status if isinstance(data, SupportTicket) else None,
    )


def scenario_trace(case: CaseResult) -> ScenarioTrace:
    if case.result is None:
        return ScenarioTrace(events=(), state=None, state_source="unavailable")
    state = case.result.state
    events = tuple(
        _event(step, entry) for step, entry in enumerate(case.result.trace.tools, 1)
    )
    return ScenarioTrace(
        events=events,
        state=state,
        state_source=(
            "recorded_snapshots"
            if state is not None
            else "recorded_mutations"
            if any(event.mutation for event in events)
            else "unavailable"
        ),
    )


def run_results(overview: RunOverview, checkpoint: BenchmarkRun) -> RunResults:
    # Report contains aggregate metrics and case summaries. The checkpoint trace,
    # manifest provider details, grading findings, and free text stay on the host.
    return RunResults(run=overview, report=build_report(checkpoint))
