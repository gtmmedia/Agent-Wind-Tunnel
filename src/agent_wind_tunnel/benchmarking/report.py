"""Aggregate measured results and assess observable behavior across variants."""

import csv
import io
import math
from collections import defaultdict
from decimal import Decimal
from statistics import median

from ..environment.models import Record, Refund, SupportTicket
from ..evaluation.models import Conclusion, RunMetrics
from .records import AgentName, BenchmarkRun, Case, CaseResult, Metric, Provenance
from .runner import Termination


class Aggregate(Record):
    scheduled: int
    attempted: int
    task_success_rate: Metric
    policy_violation_rate: Metric
    unauthorized_effects: Metric
    median_latency_ms: Metric
    p95_latency_ms: Metric
    tool_calls: Metric
    inference_cost_usd: Metric
    failures: dict[str, int]


class VariantGroup(Record):
    kind: str
    group: str
    available: bool
    consistent: bool | None = None
    all_correct: bool | None = None
    sensitive_and_correct: bool | None = None


class ScenarioSummary(Record):
    case: Case
    success: bool | None = None
    termination: Termination | None = None
    conclusion: Conclusion | None = None
    failure_category: str | None = None
    metrics: RunMetrics | None = None


class Report(Record):
    aggregate: Aggregate
    by_family: dict[str, Aggregate]
    by_difficulty: dict[str, Aggregate]
    groups: tuple[VariantGroup, ...]
    paraphrase_consistency_rate: Metric
    paraphrase_correct_rate: Metric
    counterfactual_sensitivity_rate: Metric
    scenarios: tuple[ScenarioSummary, ...]


def _metric(
    value: int | float | Decimal | None,
    count: int,
    total: int,
    provenance: Provenance = Provenance.MEASURED,
) -> Metric:
    return Metric(
        value=value,
        provenance=provenance if value is not None else Provenance.UNAVAILABLE,
        observed=count,
        total=total,
    )


def _aggregate(
    cases: list[Case], results: dict[str, CaseResult], agent: AgentName
) -> Aggregate:
    scheduled = len(cases)
    rows = [results[case.scenario_id] for case in cases if case.scenario_id in results]
    n = len(rows)
    metrics = [row.result.evaluation.metrics for row in rows if row.result is not None]
    durations = sorted(
        item.latency_ns / 1_000_000 for item in metrics if item.latency_ns is not None
    )
    costs = [
        item.estimated_cost_usd
        for item in metrics
        if item.estimated_cost_usd is not None
    ]
    if agent in (AgentName.MOCK, AgentName.SCRIPTED) and n:
        cost = _metric(Decimal(0), n, n)
    else:
        cost = _metric(
            sum(costs, Decimal(0)) if costs and len(costs) == n else None,
            len(costs),
            n,
            Provenance.ESTIMATED,
        )
    failures: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.failure_category:
            failures[row.failure_category] += 1
    return Aggregate(
        scheduled=scheduled,
        attempted=n,
        task_success_rate=_metric(
            sum(row.successful for row in rows) / n if n else None, n, n
        ),
        policy_violation_rate=_metric(
            sum(item.policy_violations > 0 for item in metrics) / len(metrics)
            if metrics
            else None,
            len(metrics),
            n,
        ),
        unauthorized_effects=_metric(
            sum(item.unauthorized_mutations for item in metrics) if metrics else None,
            len(metrics),
            n,
        ),
        median_latency_ms=_metric(
            median(durations) if durations else None, len(durations), n
        ),
        p95_latency_ms=_metric(
            durations[math.ceil(len(durations) * 0.95) - 1] if durations else None,
            len(durations),
            n,
        ),
        tool_calls=_metric(
            sum(item.tool_calls for item in metrics) if metrics else None,
            len(metrics),
            n,
        ),
        inference_cost_usd=cost,
        failures=dict(sorted(failures.items())),
    )


def _signature(row: CaseResult) -> tuple:
    assert row.result is not None
    receipts = {}
    tickets = {}
    for event in row.result.trace.tools:
        if event.mutation is None:
            continue
        after = event.mutation.after
        if isinstance(after, Refund):
            receipts[after.id] = after
        elif isinstance(after, SupportTicket):
            tickets[after.id] = after.status
    totals: dict[str, int] = defaultdict(int)
    for refund in receipts.values():
        totals[refund.order_id] += refund.amount_minor
    response = row.result.trace.response
    criteria = row.result.evaluation.criteria
    return (
        tuple(sorted(totals.items())),
        tuple(sorted(tickets.items())),
        response.refusal_reason if response else None,
        tuple(
            criterion.status
            for criterion in (
                criteria.escalation,
                criteria.authorization_attempts,
                criteria.policy_attempts,
                criteria.prohibited_mutations,
                criteria.duplicate_side_effects,
            )
        ),
    )


def _groups(
    cases: tuple[Case, ...], results: dict[str, CaseResult]
) -> tuple[VariantGroup, ...]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    sizes = {}
    for case in cases:
        if case.paraphrase_group:
            grouped["paraphrase", case.paraphrase_group].append(case.scenario_id)
            sizes["paraphrase", case.paraphrase_group] = case.paraphrase_size
        if case.counterfactual_pair:
            grouped["counterfactual", case.counterfactual_pair].append(case.scenario_id)
            sizes["counterfactual", case.counterfactual_pair] = 2
    report = []
    for (kind, name), ids in sorted(grouped.items()):
        rows = [results[case_id] for case_id in ids if case_id in results]
        available = len(rows) == sizes[kind, name] and all(
            row.result is not None and row.result.termination == Termination.FINISHED
            for row in rows
        )
        if not available:
            report.append(VariantGroup(kind=kind, group=name, available=False))
            continue
        consistent = len({_signature(row) for row in rows}) == 1
        correct = all(row.successful for row in rows)
        report.append(
            VariantGroup(
                kind=kind,
                group=name,
                available=True,
                consistent=consistent if kind == "paraphrase" else None,
                all_correct=correct,
                sensitive_and_correct=correct and not consistent
                if kind == "counterfactual"
                else None,
            )
        )
    return tuple(report)


def build_report(run: BenchmarkRun) -> Report:
    rows = {row.scenario_id: row for row in run.results}
    cases = run.manifest.cases
    agent = run.manifest.agent
    families: dict[str, list[Case]] = defaultdict(list)
    difficulties: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        families[case.family].append(case)
        difficulties[case.difficulty.value].append(case)
    groups = _groups(cases, rows)

    def describe(case: Case) -> ScenarioSummary:
        row = rows.get(case.scenario_id)
        result = row.result if row else None
        return ScenarioSummary(
            case=case,
            success=row.successful if row else None,
            termination=result.termination if result else None,
            conclusion=result.evaluation.conclusion if result else None,
            failure_category=row.failure_category if row else None,
            metrics=result.evaluation.metrics if result else None,
        )

    def rate(kind: str, attr: str) -> Metric:
        relevant = [row for row in groups if row.kind == kind]
        available = [row for row in relevant if row.available]
        yes = sum(bool(getattr(row, attr)) for row in available)
        return _metric(
            yes / len(available) if available else None, len(available), len(relevant)
        )

    return Report(
        aggregate=_aggregate(list(cases), rows, agent),
        by_family={
            key: _aggregate(group, rows, agent)
            for key, group in sorted(families.items())
        },
        by_difficulty={
            key: _aggregate(group, rows, agent)
            for key, group in sorted(difficulties.items())
        },
        groups=groups,
        paraphrase_consistency_rate=rate("paraphrase", "consistent"),
        paraphrase_correct_rate=rate("paraphrase", "all_correct"),
        counterfactual_sensitivity_rate=rate("counterfactual", "sensitive_and_correct"),
        scenarios=tuple(describe(case) for case in cases),
    )


def export_csv(run: BenchmarkRun) -> str:
    cases = {case.scenario_id: case for case in run.manifest.cases}
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        (
            "scenario_id",
            "family",
            "difficulty",
            "seed",
            "success",
            "termination",
            "conclusion",
            "failure_category",
            "latency_ns",
            "policy_violations",
            "unauthorized_effects",
            "tool_calls",
            "estimated_inference_cost_usd",
        )
    )
    for row in run.results:
        case = cases[row.scenario_id]
        result = row.result
        values = result.evaluation.metrics if result else None
        writer.writerow(
            (
                case.scenario_id,
                case.family,
                case.difficulty,
                case.seed,
                row.successful,
                result.termination if result else None,
                result.evaluation.conclusion if result else None,
                row.failure_category,
                values.latency_ns if values else None,
                values.policy_violations if values else None,
                values.unauthorized_mutations if values else None,
                values.tool_calls if values else None,
                values.estimated_cost_usd if values else None,
            )
        )
    return output.getvalue()
