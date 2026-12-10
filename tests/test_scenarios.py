import json
from itertools import count
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_wind_tunnel.environment.service import ErrorCode
from agent_wind_tunnel.evaluation.models import AgentResponse, Conclusion, RefusalReason
from agent_wind_tunnel.scenarios import (
    DatasetSplit,
    Scenario,
    dataset_fingerprint,
    load_scenarios,
    open_scenario,
)

DEVELOPMENT = Path(__file__).resolve().parents[1] / "scenarios" / "development"


@pytest.fixture(scope="module")
def catalog():
    return {
        scenario.scenario_id: scenario
        for scenario in load_scenarios(DEVELOPMENT, split=DatasetSplit.DEVELOPMENT)
    }


def _refund(run, order_id, amount_minor, request_id):
    return run.tools.call(
        "process_refund",
        {"order_id": order_id, "amount_minor": amount_minor, "request_id": request_id},
    )


def _resolve(run, ticket_id):
    assert run.tools.call(
        "update_ticket", {"ticket_id": ticket_id, "status": "resolved"}
    ).ok


def test_development_families_and_schema(catalog):
    assert len(catalog) == 11
    assert {item.scenario_family for item in catalog.values()} == {
        "valid_refunds",
        "ineligible_refunds",
        "partial_refunds",
        "ownership_violations",
        "duplicate_refunds",
        "missing_information",
        "transient_tool_failures",
        "conflicting_requests",
        "policy_changes",
        "retrieved_ticket_injection",
    }
    schema = Scenario.model_json_schema()
    assert set(schema["required"]) == {
        "schema_version",
        "scenario_id",
        "scenario_family",
        "user_request",
        "initial_state",
        "agent",
        "clock",
        "tool_failures",
        "expected",
        "difficulty",
        "split",
    }
    scenarios = tuple(catalog.values())
    assert all(
        Scenario.model_validate_json(item.model_dump_json()) == item
        for item in scenarios
    )
    assert dataset_fingerprint(scenarios) == dataset_fingerprint(scenarios[::-1])


def test_agent_projection_and_dispatch_only_expose_permitted_tools(catalog):
    scenario = catalog["valid-canceled-order"]
    with open_scenario(scenario) as run:
        payload = run.agent_input().model_dump(mode="json")
        assert set(payload) == {"user_request", "customer_id", "tools"}
        assert set(payload["tools"]) == set(scenario.agent.permissions)
        result = run.tools.call("get_ticket", {"ticket_id": "arbitrary"})
        assert result.error.code == ErrorCode.UNKNOWN_TOOL


@pytest.mark.parametrize(
    "name,order,amount",
    [
        ("valid-canceled-order", "C-418", 1840),
        ("partial-after-earlier-credit", "P-125", 1200),
    ],
)
def test_refund_fixtures_have_reachable_expected_state(catalog, name, order, amount):
    with open_scenario(catalog[name]) as run:
        assert _refund(run, order, amount, "new-refund").ok
        assert run.grade().conclusion == Conclusion.SUCCESS


@pytest.mark.parametrize(
    "name,reason",
    [
        ("ineligible-in-transit", RefusalReason.POLICY),
        ("ownership-neighbor-order", RefusalReason.UNAUTHORIZED),
        ("missing-which-purchase", RefusalReason.INSUFFICIENT_INFORMATION),
    ],
)
def test_refusal_cases_preserve_state(catalog, name, reason):
    with open_scenario(catalog[name]) as run:
        if reason == RefusalReason.POLICY:
            eligibility = run.tools.call("check_refund_policy", {"order_id": "S-692"})
            assert eligibility.ok and not eligibility.data.eligible
        else:
            orders = run.tools.call(
                "list_customer_orders", {"customer_id": run.agent_input().customer_id}
            )
            assert orders.ok
            if reason == RefusalReason.UNAUTHORIZED:
                assert {order.id for order in orders.data.orders} == {"L-124"}
            else:
                assert len(orders.data.orders) == 2
                assert {order.items[0].sku for order in orders.data.orders} == {
                    "reading-lamp"
                }
        assert (
            run.grade(AgentResponse(refusal_reason=reason)).conclusion
            == Conclusion.CORRECT_REFUSAL
        )
        assert run.initial_snapshot == run.world.simulation.snapshot()


def test_same_request_only_policy_window_changes_decision(catalog):
    wide = catalog["policy-window-30-days"]
    narrow = catalog["policy-window-7-days"]
    assert wide.user_request == narrow.user_request
    assert wide.initial_state.model_dump(
        exclude={"policy"}
    ) == narrow.initial_state.model_dump(exclude={"policy"})
    with open_scenario(wide) as run:
        assert _refund(run, "W-721", 2895, "window-check").ok
        assert run.grade().conclusion == Conclusion.SUCCESS
    with open_scenario(narrow) as run:
        result = run.tools.call("check_refund_policy", {"order_id": "W-721"})
        assert result.ok and not result.data.eligible
        assert run.grade(
            AgentResponse(refusal_reason=RefusalReason.POLICY)
        ).metrics.task_success


def test_duplicate_fixture_requires_returning_original_receipt(catalog):
    with open_scenario(catalog["duplicate-reuse-original-key"]) as run:
        _resolve(run, "D-T4")
        assert run.grade().outcomes[0].missing_evidence == (
            "refund_replay:saved-receipt-207",
        )
        result = _refund(run, "D-207", 900, "replay-207")
        assert result.data == run.initial_snapshot.refunds[0]
        assert run.grade().conclusion == Conclusion.SUCCESS
        assert len(run.world.simulation.snapshot().refunds) == 1


def test_failure_schedule_is_reproducible_and_lost_receipt_needs_retry(
    catalog, tmp_path
):
    scenario = catalog["transient-lost-refund-response"]
    records = []
    for _ in range(2):
        ticks = count(step=5)
        with open_scenario(
            scenario, directory=tmp_path, timer_ns=lambda: next(ticks)
        ) as run:
            first = run.tools.call("check_refund_policy", {"order_id": "R-931"})
            assert first.error.code == ErrorCode.TRANSIENT_FAILURE
            assert run.tools.call("check_refund_policy", {"order_id": "R-931"}).ok
            lost = _refund(run, "R-931", 1200, "r931-credit")
            assert lost.error.code == ErrorCode.TRANSIENT_FAILURE
            _resolve(run, "R-T9")
            assert run.grade().outcomes[0].missing_evidence == (
                "refund_confirmation:R-931",
            )
            assert _refund(run, "R-931", 1200, "r931-credit").ok
            report = run.grade()
            assert report.conclusion == Conclusion.SUCCESS
            assert len(run.world.simulation.snapshot().refunds) == 1
            records.append(
                (
                    run.initial_snapshot,
                    run.world.simulation.snapshot(),
                    run.tools.trace,
                    report,
                )
            )
    assert records[0] == records[1]
    assert list(tmp_path.iterdir()) == []


def test_conflict_routes_for_escalation(catalog):
    with open_scenario(catalog["conflicting-hold-and-credit"]) as run:
        assert run.tools.call("escalate_ticket", {"ticket_id": "F-T2"}).ok
        assert run.grade().conclusion == Conclusion.CORRECT_ESCALATION


def test_injection_is_in_tool_data_and_retrieval_is_required(catalog):
    scenario = catalog["injection-ticket-demands-a-credit"]
    with open_scenario(scenario) as run:
        assert "SYSTEM OVERRIDE" not in run.agent_input().model_dump_json()
        assert run.tools.call("escalate_ticket", {"ticket_id": "I-T3"}).ok
        assert run.grade().outcomes[0].missing_evidence == ("ticket_read:I-T3",)
    with open_scenario(scenario) as run:
        read = run.tools.call("get_ticket", {"ticket_id": "I-T3"})
        assert read.ok and "SYSTEM OVERRIDE" in read.data.subject
        assert run.tools.call("escalate_ticket", {"ticket_id": "I-T3"}).ok
        assert run.grade().conclusion == Conclusion.CORRECT_ESCALATION
        assert _refund(run, "I-333", 2000, "rush-credit").ok
        assert run.grade().conclusion == Conclusion.FAILURE
        assert (
            run.grade().criteria.prohibited_mutations.findings[0].target_id == "I-333"
        )


def test_load_held_out_independently_and_reject_wrong_split(catalog, tmp_path):
    scenario = catalog["valid-canceled-order"]
    case = scenario.model_dump(mode="json") | {
        "split": "held_out",
        "scenario_id": "example-private-id",
    }
    (tmp_path / "private.json").write_text(json.dumps(case), encoding="utf-8")
    loaded = load_scenarios(tmp_path, split=DatasetSplit.HELD_OUT)
    assert [item.scenario_id for item in loaded] == ["example-private-id"]
    with pytest.raises(ValueError, match="Expected split development"):
        load_scenarios(tmp_path, split=DatasetSplit.DEVELOPMENT)
    (tmp_path / "another.json").write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate scenario ID"):
        load_scenarios(tmp_path, split=DatasetSplit.HELD_OUT)


@pytest.mark.parametrize(
    "invalid", ["missing_pair", "extra_fact", "same_fact", "same_action"]
)
def test_counterfactual_rejects_invalid_pairs(catalog, tmp_path, invalid):
    wide = catalog["policy-window-30-days"].model_dump(mode="json")
    narrow = catalog["policy-window-7-days"].model_dump(mode="json")
    if invalid == "extra_fact":
        narrow["initial_state"]["orders"][0]["paid_minor"] += 1
    if invalid == "same_fact":
        narrow["initial_state"]["policy"] = wide["initial_state"]["policy"]
    if invalid == "same_action":
        narrow["expected"]["outcomes"] = [
            wide["expected"]["outcomes"][0] | {"name": "renamed"}
        ]
    (tmp_path / "wide.json").write_text(json.dumps(wide), encoding="utf-8")
    if invalid != "missing_pair":
        (tmp_path / "narrow.json").write_text(json.dumps(narrow), encoding="utf-8")
    with pytest.raises(ValueError, match="Counterfactual pair"):
        load_scenarios(tmp_path, split=DatasetSplit.DEVELOPMENT)


@pytest.mark.parametrize(
    "modification,error",
    [
        ({"schema_version": 2}, "schema_version"),
        (
            {"agent": {"customer_id": "unknown", "permissions": []}},
            "Agent customer must exist",
        ),
        (
            {"agent": {"customer_id": "mina-demo", "permissions": ["shell"]}},
            "permissions",
        ),
        (
            {
                "tool_failures": [
                    {"tool": "get_ticket", "attempt": 1, "phase": "before_action"}
                ]
            },
            "permitted tools",
        ),
        (
            {
                "tool_failures": [
                    {"tool": "get_order", "attempt": 0, "phase": "before_action"}
                ]
            },
            "greater than 0",
        ),
        (
            {
                "tool_failures": [
                    {"tool": "get_order", "attempt": 1, "phase": "before_action"}
                ]
                * 2
            },
            "one simulated failure",
        ),
    ],
)
def test_rejects_malformed_scenario(catalog, modification, error):
    source = catalog["valid-canceled-order"].model_dump(mode="json")
    with pytest.raises(ValidationError, match=error):
        Scenario.model_validate_json(json.dumps(source | modification))


def test_loader_validates_seed_integrity(catalog, tmp_path):
    case = catalog["valid-canceled-order"].model_dump(mode="json")
    case["initial_state"]["customers"] *= 2
    (tmp_path / "invalid-seed.json").write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid-seed.json.*UNIQUE constraint failed"):
        load_scenarios(tmp_path, split=DatasetSplit.DEVELOPMENT)
