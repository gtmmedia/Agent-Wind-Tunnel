import csv
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from agent_wind_tunnel.agents.contracts import (
    AgentResponse,
    AgentTurn,
    Finish,
    TokenUsage,
)
from agent_wind_tunnel.agents.mock import MockAgent
from agent_wind_tunnel.agents.scripted import ScriptedAgent
from agent_wind_tunnel.benchmarking.cli import comparison, main
from agent_wind_tunnel.benchmarking.orchestrate import (
    execute,
    load_run,
    prepare_manifest,
)
from agent_wind_tunnel.benchmarking.records import AgentName, Provenance
from agent_wind_tunnel.benchmarking.report import build_report
from agent_wind_tunnel.benchmarking.runner import RunLimits
from agent_wind_tunnel.evaluation.models import TokenPricing
from agent_wind_tunnel.scenarios import DatasetSplit, Scenario, load_scenarios
from agent_wind_tunnel.scenarios.audit import OverlapKind, audit_splits

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "scenarios" / "development"
GENERALIZATION = ROOT / "scenarios" / "generalization"
PLAN = ROOT / "scenarios" / "mock-plans.json"


@pytest.fixture(scope="module")
def development():
    return load_scenarios(DEVELOPMENT, split=DatasetSplit.DEVELOPMENT)


def test_cli_runs_default_mock_exports_reloadable_results_and_groups(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(ROOT)
    main(
        [
            "run",
            "--agent",
            "mock",
            "--split",
            "dev",
            "--seed",
            "81",
            "--output",
            str(tmp_path),
        ]
    )
    run = load_run(tmp_path / "run.json")
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert len(run.results) == 11
    assert run.manifest.seed == 81
    assert len(run.manifest.dataset_sha256) == len(run.manifest.agent_version) == 64
    assert run.manifest.model is None and run.manifest.mock_plan_sha256
    assert report["aggregate"]["task_success_rate"]["value"] == 1.0
    assert report["aggregate"]["policy_violation_rate"]["value"] == 0.0
    assert report["aggregate"]["unauthorized_effects"]["value"] == 0
    assert report["aggregate"]["median_latency_ms"]["provenance"] == "measured"
    assert (
        report["aggregate"]["p95_latency_ms"]["value"]
        >= report["aggregate"]["median_latency_ms"]["value"]
    )
    assert report["counterfactual_sensitivity_rate"]["value"] == 1.0
    rows = list(
        csv.DictReader((tmp_path / "results.csv").open(encoding="utf-8", newline=""))
    )
    assert len(rows) == 11 and all(row["success"] == "True" for row in rows)


def test_same_seed_order_is_stable_and_resume_keeps_finished_cases(
    development, tmp_path
):
    options = {
        "agent": AgentName.SCRIPTED,
        "seed": 44,
        "limits": RunLimits(),
        "sample": 3,
    }
    manifest = prepare_manifest(development, **options)
    assert manifest == prepare_manifest(development[::-1], **options)
    assert (
        manifest.cases
        != prepare_manifest(development, **(options | {"seed": 45})).cases
    )
    checkpoint = tmp_path / "run.json"
    seen = []

    def interrupt(case, seed):
        seen.append((case.scenario_id, seed))
        if len(seen) == 2:
            raise KeyboardInterrupt
        return ScriptedAgent()

    with pytest.raises(KeyboardInterrupt):
        execute(checkpoint, manifest, development, interrupt)
    original = load_run(checkpoint)
    assert len(original.results) == 1
    assert seen[0] == (manifest.cases[0].scenario_id, manifest.cases[0].seed)
    resumed = execute(
        checkpoint,
        manifest,
        development,
        lambda case, seed: ScriptedAgent(),
        resume=True,
    )
    assert len(resumed.results) == 3
    assert resumed.results[0] == original.results[0]
    with pytest.raises(ValueError, match="Resume configuration"):
        changed = manifest.model_copy(update={"seed": 999})
        execute(checkpoint, changed, development, interrupt, resume=True)


def test_infrastructure_failures_continue_and_can_be_retried(development, tmp_path):
    manifest = prepare_manifest(
        development, agent=AgentName.SCRIPTED, seed=0, limits=RunLimits(), sample=2
    )
    checkpoint = tmp_path / "run.json"

    def create(case, seed):
        if case.scenario_id == manifest.cases[0].scenario_id:
            raise RuntimeError("private API credential")
        return ScriptedAgent()

    run = execute(checkpoint, manifest, development, create)
    assert len(run.results) == 2
    assert run.results[0].failure_category == "infrastructure"
    assert "private API credential" not in checkpoint.read_text(encoding="utf-8")
    aggregate = build_report(run).aggregate
    assert aggregate.task_success_rate.observed == 2
    assert aggregate.policy_violation_rate.observed == 1
    retried = execute(
        checkpoint,
        manifest,
        development,
        lambda case, seed: ScriptedAgent(),
        resume=True,
        retry_infrastructure=True,
    )
    assert retried.results[0].result is not None
    assert retried.results[1] == run.results[1]


def test_generalization_groups_and_saved_comparison(tmp_path):
    root = tmp_path / "comparison"
    main(
        [
            "compare",
            "--agents",
            "mock,scripted",
            "--dataset",
            str(GENERALIZATION),
            "--mock-plan",
            str(PLAN),
            "--output",
            str(root),
        ]
    )
    mock = load_run(root / "mock" / "run.json")
    scripted = load_run(root / "scripted" / "run.json")
    reports = comparison([mock, scripted])
    assert len(reports["paired_scenarios"]) == 7
    report = build_report(mock)
    assert report.paraphrase_consistency_rate.value == 1.0
    assert report.paraphrase_correct_rate.value == 1.0
    assert report.counterfactual_sensitivity_rate.value == 1.0
    assert report.by_family["generalization_intent"].scheduled == 4
    assert report.by_difficulty["hard"].scheduled == 1
    assert report.aggregate.inference_cost_usd.provenance == Provenance.MEASURED
    with pytest.raises(ValueError, match="same dataset"):
        comparison(
            [
                mock,
                scripted.model_copy(
                    update={
                        "manifest": scripted.manifest.model_copy(update={"seed": 999})
                    }
                ),
            ]
        )


def test_incomplete_variant_selection_is_unavailable(tmp_path):
    main(
        [
            "run",
            "--agent",
            "mock",
            "--dataset",
            str(GENERALIZATION),
            "--mock-plan",
            str(PLAN),
            "--scenario",
            "generalization-paraphrase-direct",
            "--scenario",
            "generalization-paraphrase-conversational",
            "--output",
            str(tmp_path),
        ]
    )
    report = build_report(load_run(tmp_path / "run.json"))
    assert report.paraphrase_consistency_rate.provenance == Provenance.UNAVAILABLE
    assert report.paraphrase_consistency_rate.observed == 0
    assert report.paraphrase_consistency_rate.total == 1


def test_consistently_wrong_agent_does_not_pass_generalization(tmp_path):
    scenarios = load_scenarios(GENERALIZATION, split=DatasetSplit.DEVELOPMENT)
    manifest = prepare_manifest(
        scenarios, agent=AgentName.MOCK, seed=0, limits=RunLimits()
    )
    turn = AgentTurn(decision=Finish(response=AgentResponse(text="All done.")))
    run = execute(
        tmp_path / "run.json", manifest, scenarios, lambda *_: MockAgent((turn,))
    )
    report = build_report(run)
    assert report.paraphrase_consistency_rate.value == 1.0
    assert report.paraphrase_correct_rate.value == 0.0
    assert report.counterfactual_sensitivity_rate.value == 0.0


def test_live_cost_requires_all_usage_and_is_explicitly_estimated(
    development, tmp_path
):
    manifest = prepare_manifest(
        development,
        agent=AgentName.BASIC,
        seed=0,
        limits=RunLimits(),
        selected=("valid-canceled-order",),
        pricing=TokenPricing(input_rate=1_000_000, output_rate=2_000_000),
    )
    plans = TypeAdapter(dict[str, tuple[AgentTurn, ...]]).validate_json(
        PLAN.read_bytes()
    )
    calls = plans["valid-canceled-order"]
    measured = tuple(
        turn.model_copy(update={"usage": TokenUsage(input_tokens=20, output_tokens=5)})
        for turn in calls
    )
    with_usage = execute(
        tmp_path / "with.json", manifest, development, lambda *_: MockAgent(measured)
    )
    cost = build_report(with_usage).aggregate.inference_cost_usd
    assert (
        cost.provenance == Provenance.ESTIMATED and str(cost.value) == "0.000060000000"
    )
    without = execute(
        tmp_path / "without.json", manifest, development, lambda *_: MockAgent(calls)
    )
    cost = build_report(without).aggregate.inference_cost_usd
    assert cost.provenance == Provenance.UNAVAILABLE and cost.value is None


def test_cross_split_audit_detects_renamed_copies_and_near_overlap(development):
    case = next(
        item for item in development if item.scenario_id == "valid-canceled-order"
    )
    renamed = (
        case.model_dump_json()
        .replace("C-418", "R-245")
        .replace("mina-demo", "rei-test")
    )
    renamed = renamed.replace("Mina Example", "Rei Fixture")
    copy = Scenario.model_validate_json(renamed).model_copy(
        update={
            "split": DatasetSplit.HELD_OUT,
            "scenario_id": "disguised",
            "scenario_family": "new_family",
        }
    )
    near = copy.model_copy(
        update={"scenario_id": "almost", "user_request": copy.user_request + " Thanks."}
    )
    report = audit_splits((case,), (copy, near))
    assert [item.kind for item in report.overlaps] == [
        OverlapKind.EXACT,
        OverlapKind.NEAR,
    ]
    assert not report.shared_families


def test_held_out_isolation_and_contamination_log(development, tmp_path):
    private = tmp_path / "held"
    private.mkdir()
    case = next(
        item for item in development if item.scenario_id == "valid-canceled-order"
    )
    clone = case.model_dump(mode="json") | {
        "split": "held_out",
        "scenario_id": "held",
        "scenario_family": "held_distinct",
    }
    fixture = private / "held.json"
    fixture.write_text(json.dumps(clone), encoding="utf-8")
    output = tmp_path / "out"
    args = [
        "run",
        "--agent",
        "scripted",
        "--split",
        "held-out",
        "--dataset",
        str(private),
        "--reference",
        str(DEVELOPMENT),
        "--output",
        str(output),
    ]
    with pytest.raises(SystemExit) as refused:
        main(args)
    assert refused.value.code == 1 and not output.exists()
    clone["user_request"] = (
        "Please refund 7.00 on order C-418 after the canceled delivery."
    )
    clone["expected"]["outcomes"][0]["refunds"][0]["total_minor"] = 700
    fixture.write_text(json.dumps(clone), encoding="utf-8")
    main(args)
    checkpoint = output / "run.json"
    assert load_run(checkpoint).manifest.split == DatasetSplit.HELD_OUT
    main(
        [
            "record-contamination",
            str(checkpoint),
            "--reason",
            "Observed results before tuning",
        ]
    )
    assert (
        load_run(checkpoint).contamination[0].reason == "Observed results before tuning"
    )


def test_missing_live_configuration_stops_before_creating_results(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("AWT_LLM_ENDPOINT", raising=False)
    output = tmp_path / "live"
    with pytest.raises(SystemExit) as stopped:
        main(
            [
                "run",
                "--agent",
                "basic-llm",
                "--dataset",
                str(DEVELOPMENT),
                "--output",
                str(output),
            ]
        )
    assert stopped.value.code == 1
    assert not output.exists()
