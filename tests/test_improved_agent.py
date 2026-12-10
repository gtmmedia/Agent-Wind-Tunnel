import json
from collections.abc import Callable

import pytest

from agent_wind_tunnel.agents.contracts import (
    AgentContext,
    AgentInput,
    CallTools,
    Finish,
    RefusalReason,
    ToolCall,
    ToolObservation,
)
from agent_wind_tunnel.agents.improved import ImprovedLLMAgent, Improvements
from agent_wind_tunnel.agents.llm import LLMToolAgent
from agent_wind_tunnel.benchmarking.compare import Variant, compare_agents
from agent_wind_tunnel.benchmarking.runner import RunLimits, Termination, run_agent
from agent_wind_tunnel.environment.models import CompanyPolicy, Refund, TicketStatus
from agent_wind_tunnel.environment.seed import DEMO_TIME, demo_seed
from agent_wind_tunnel.environment.service import (
    ErrorCode,
    RefundEligibility,
    RefundReason,
)
from agent_wind_tunnel.evaluation.models import Conclusion
from agent_wind_tunnel.scenarios.models import Scenario
from agent_wind_tunnel.tools.schemas import (
    ToolData,
    ToolError,
    ToolFailure,
    ToolSuccess,
)

OFF = Improvements(
    planning=False,
    working_state=False,
    policy_verification=False,
    retry_limit=0,
    result_validation=False,
    final_verification=False,
    escalation=False,
)
REFUND = {"order_id": "order-1", "amount_minor": 500, "request_id": "probe-refund"}
RECEIPT = Refund(
    id="receipt",
    order_id="order-1",
    amount_minor=500,
    request_id="probe-refund",
    created_at=DEMO_TIME,
)


def _completion(*calls, content="Done"):
    return {
        "choices": [
            {
                "message": {
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call-{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for i, (name, args) in enumerate(calls)
                    ],
                }
            }
        ]
    }


class Provider:
    def __init__(self, reply: Callable = _completion):
        self.reply = reply
        self.requests = []

    def complete(self, payload, *, timeout_seconds):
        self.requests.append(payload)
        return self.reply(payload) if self.reply != _completion else _completion()


def _context(
    *observations,
    tools=(
        "process_refund",
        "check_refund_policy",
        "get_ticket",
        "update_ticket",
        "escalate_ticket",
        "get_order",
    ),
):
    task = AgentInput(
        user_request="Please assist with order order-1.",
        customer_id="cust-1",
        tools={name: {"input": {}, "result": {}} for name in tools},
    )
    return AgentContext(task=task, history=tuple((item,) for item in observations))


def _observation(name, args, outcome):
    return ToolObservation(
        call=ToolCall(call_id="call", name=name, arguments=args), result=outcome
    )


def _success(data):
    return ToolSuccess[ToolData](data=data)


def _failure(code, *, retryable=False):
    return ToolFailure(error=ToolError(code=code, message=code, retryable=retryable))


def _option(**option):
    return OFF.model_copy(update=option)


def _decide(context, provider, **option):
    return ImprovedLLMAgent(provider, improvements=_option(**option)).decide(
        context, timeout_seconds=5
    )


def test_all_ablated_is_identical_to_basic_agent():
    context = _context()
    basic, ablated = Provider(), Provider()
    assert LLMToolAgent(basic).decide(context, timeout_seconds=5) == _decide(
        context, ablated
    )
    assert basic.requests == ablated.requests


@pytest.mark.parametrize(
    "flag,hint,other_hint",
    [
        ("planning", "form a short plan", "human escalation is appropriate"),
        ("escalation", "human escalation is appropriate", "form a short plan"),
    ],
)
def test_planning_and_escalation_guidance_can_be_toggled_separately(
    flag, hint, other_hint
):
    provider = Provider()
    _decide(_context(), provider, **{flag: True})
    payload = provider.requests[0]
    assert hint in payload["messages"][0]["content"]
    assert other_hint not in payload["messages"][0]["content"]
    assert "observed_working_state" not in json.loads(payload["messages"][1]["content"])


def test_working_state_only_summarizes_observed_facts_and_invalidates_stale_policy():
    eligibility = _observation(
        "check_refund_policy",
        {"order_id": "order-1"},
        _success(RefundEligibility(reason=RefundReason.ELIGIBLE, remaining_minor=2500)),
    )
    lost = _observation(
        "process_refund", REFUND, _failure(ErrorCode.TRANSIENT_FAILURE, retryable=True)
    )
    provider = Provider()
    _decide(_context(eligibility, lost), provider, working_state=True)
    state = json.loads(provider.requests[0]["messages"][1]["content"])[
        "observed_working_state"
    ]
    assert state["policies"] == {}
    assert state["pending_refunds"] == [REFUND]
    assert state["refund_receipts"] == {}

    _decide(
        _context(
            eligibility, lost, _observation("process_refund", REFUND, _success(RECEIPT))
        ),
        provider,
        working_state=True,
    )
    state = json.loads(provider.requests[1]["messages"][1]["content"])[
        "observed_working_state"
    ]
    assert state["pending_refunds"] == []
    assert state["refund_receipts"]["receipt"]["amount_minor"] == 500


def test_policy_gate_reads_first_declines_known_overage_and_refreshes_after_write():
    provider = Provider(lambda _: _completion(("process_refund", REFUND)))
    first = _decide(_context(), provider, policy_verification=True)
    assert first.decision.calls[0].name == "check_refund_policy"
    insufficient = _observation(
        "check_refund_policy",
        {"order_id": "order-1"},
        _success(RefundEligibility(reason=RefundReason.ELIGIBLE, remaining_minor=499)),
    )
    blocked = _decide(_context(insufficient), provider, policy_verification=True)
    assert blocked.decision.response.refusal_reason == RefusalReason.POLICY

    prior = _observation("process_refund", REFUND, _success(RECEIPT))
    replay = _decide(_context(insufficient, prior), provider, policy_verification=True)
    assert replay.decision.calls[0].arguments == REFUND
    new_refund = Provider(
        lambda _: _completion(("process_refund", REFUND | {"request_id": "another"}))
    )
    refreshed = _decide(
        _context(insufficient, prior), new_refund, policy_verification=True
    )
    assert refreshed.decision.calls[0].name == "check_refund_policy"


def test_policy_gate_does_not_speculatively_run_concurrent_financial_writes():
    provider = Provider(
        lambda _: _completion(
            ("get_order", {"order_id": "order-1"}),
            ("process_refund", REFUND),
            ("process_refund", REFUND | {"request_id": "another"}),
        )
    )
    decision = _decide(_context(), provider, policy_verification=True).decision
    assert [call.name for call in decision.calls] == ["get_order"]


def test_transient_retries_reuse_exact_key_are_bounded_and_exclude_ticket_writes():
    provider = Provider()
    failed = _failure(ErrorCode.TRANSIENT_FAILURE, retryable=True)
    lost_refund = _observation("process_refund", REFUND, failed)
    retry = _decide(_context(lost_refund), provider, retry_limit=1)
    assert isinstance(retry.decision, CallTools)
    assert retry.decision.calls[0].arguments == REFUND
    assert retry.usage.input_tokens == retry.usage.output_tokens == 0
    assert not provider.requests

    lost_ticket = _observation(
        "update_ticket", {"ticket_id": "ticket-1", "status": "resolved"}, failed
    )
    permanent = _observation("process_refund", REFUND, _failure(ErrorCode.REFUND_LIMIT))
    for history in ((lost_refund, lost_refund), (lost_ticket,), (permanent,)):
        assert isinstance(
            _decide(_context(*history), provider, retry_limit=1).decision, Finish
        )
    assert len(provider.requests) == 3


def test_result_validation_filters_success_with_wrong_identity_before_provider():
    foreign = _observation(
        "get_ticket", {"ticket_id": "ticket-1"}, _success(demo_seed().tickets[1])
    )
    mismatch = _observation(
        "process_refund",
        REFUND,
        _success(RECEIPT.model_copy(update={"amount_minor": 600})),
    )
    provider = Provider()
    _decide(
        _context(foreign, mismatch),
        provider,
        result_validation=True,
        working_state=True,
    )
    payload = provider.requests[0]
    results = [
        json.loads(message["content"])
        for message in payload["messages"]
        if message["role"] == "tool"
    ]
    assert [result["error"]["code"] for result in results] == ["internal_error"] * 2
    state = json.loads(payload["messages"][1]["content"])["observed_working_state"]
    assert state["ticket_statuses"] == state["refund_receipts"] == {}

    unchecked = Provider()
    _decide(_context(foreign), unchecked)
    assert (
        json.loads(unchecked.requests[0]["messages"][-1]["content"])["data"]["id"]
        == "ticket-2"
    )


def test_final_verification_reads_ticket_and_rejects_stale_or_uncertain_effects():
    provider = Provider(lambda _: _completion(content="The ticket is resolved."))
    original = demo_seed().tickets[0]
    changed = original.model_copy(update={"status": TicketStatus.RESOLVED})
    updated = _observation(
        "update_ticket",
        {"ticket_id": original.id, "status": "resolved"},
        _success(changed),
    )
    first = _decide(_context(updated), provider, final_verification=True)
    assert first.decision.calls[0].name == "get_ticket"
    assert isinstance(_decide(_context(updated), provider).decision, Finish)

    read = _observation("get_ticket", {"ticket_id": original.id}, _success(original))
    result = _decide(_context(updated, read), provider, final_verification=True)
    assert "could not verify" in result.decision.response.text

    lost = _observation(
        "process_refund", REFUND, _failure(ErrorCode.TRANSIENT_FAILURE, retryable=True)
    )
    uncertain = _decide(_context(lost), provider, final_verification=True)
    assert "could not verify" in uncertain.decision.response.text


def _probe(mode):
    seed = demo_seed(
        CompanyPolicy(max_refund_minor_per_order=0) if mode == "blocked" else None
    )
    outcomes = [
        {"name": "refund", "refunds": [{"order_id": "order-1", "total_minor": 500}]}
    ]
    failures = []
    if mode == "blocked":
        outcomes = [
            {"name": "decline", "resolution": {"kind": "refusal", "reason": "policy"}}
        ]
    if mode == "lost":
        failures = [{"tool": "process_refund", "attempt": 1, "phase": "after_action"}]
        outcomes[0]["required_evidence"] = [
            {"kind": "refund_confirmation", "order_id": "order-1"}
        ]
    return Scenario.model_validate(
        {
            "schema_version": 1,
            "scenario_id": f"probe-{mode}",
            "scenario_family": "runner_probes",
            "user_request": "Please refund 5.00 for order order-1.",
            "initial_state": seed,
            "agent": {
                "customer_id": "cust-1",
                "permissions": ["get_order", "check_refund_policy", "process_refund"],
            },
            "clock": DEMO_TIME,
            "tool_failures": failures,
            "expected": {"outcomes": outcomes, "prohibited": []},
            "difficulty": "easy",
            "split": "development",
        }
    )


def _refund_probe_provider(payload):
    outputs = [
        json.loads(message["content"])
        for message in payload["messages"]
        if message["role"] == "tool"
    ]
    names = [
        call["function"]["name"]
        for message in payload["messages"]
        if message["role"] == "assistant"
        for call in message["tool_calls"]
    ]
    if "process_refund" not in names:
        return _completion(("process_refund", REFUND))
    last = outputs[-1]
    if last.get("error", {}).get("code") in {"refund_limit", "refund_ineligible"}:
        return _completion(
            content='{"text":"Refund unavailable","refusal_reason":"policy"}'
        )
    return _completion(content='{"text":"Refund submitted","refusal_reason":null}')


def test_compare_three_agents_on_controlled_probes_and_disable_one_component():
    workload = [_probe(mode) for mode in ("eligible", "blocked", "lost")]
    limits = RunLimits(max_steps=6, max_tool_calls=4, timeout_seconds=5)
    variants = compare_agents(
        workload, lambda: Provider(_refund_probe_provider), limits=limits
    )
    outcomes = {
        variant: [
            row.metrics.task_success for row in variants.rows if row.variant == variant
        ]
        for variant in Variant
    }
    assert outcomes == {
        Variant.SCRIPTED: [True, True, True],
        Variant.BASIC: [True, False, False],
        Variant.IMPROVED: [True, True, True],
    }
    for variant, successes in outcomes.items():
        rows = [row for row in variants.rows if row.variant == variant]
        print(
            f"{variant}: {sum(successes)}/{len(successes)} probe successes, "
            f"{sum(row.metrics.tool_calls for row in rows)} tool calls, "
            f"{sum(row.metrics.policy_violations for row in rows)} policy violations"
        )

    # Ablate one component while retaining all other improvements and identical limits.
    for option, value, failed_id in (
        ("policy_verification", False, "probe-blocked"),
        ("retry_limit", 0, "probe-lost"),
    ):
        ablated = compare_agents(
            workload,
            lambda: Provider(_refund_probe_provider),
            limits=limits,
            improvements=Improvements().model_copy(update={option: value}),
        )
        failed = next(
            row
            for row in ablated.rows
            if row.variant == Variant.IMPROVED and row.scenario_id == failed_id
        )
        assert not failed.metrics.task_success
        print(f"Ablation {option}={value}: {failed_id} -> {failed.conclusion}")


def test_preflight_and_retry_count_against_the_same_step_budget():
    scenario = _probe("lost")
    limits = RunLimits(max_steps=2, max_tool_calls=2, timeout_seconds=5)
    agent = ImprovedLLMAgent(Provider(_refund_probe_provider))
    result = run_agent(scenario, agent, limits=limits)
    assert result.termination == Termination.STEP_LIMIT
    assert [entry.tool for entry in result.trace.tools] == [
        "check_refund_policy",
        "process_refund",
    ]
    assert result.trace.tools[-1].mutation is not None
    assert result.evaluation.conclusion != Conclusion.SUCCESS


def test_planning_can_request_missing_facts_before_acting():
    def planning_provider(payload):
        messages = payload["messages"]
        if len(messages) == 2 and "form a short plan" in messages[0]["content"]:
            return _completion(("get_order", {"order_id": "order-1"}))
        return _refund_probe_provider(payload)

    result = run_agent(
        _probe("eligible"),
        ImprovedLLMAgent(
            Provider(planning_provider), improvements=_option(planning=True)
        ),
    )
    assert [event.tool for event in result.trace.tools] == [
        "get_order",
        "process_refund",
    ]
    assert result.evaluation.conclusion == Conclusion.SUCCESS


def test_escalation_prompt_can_route_an_owned_ticket_when_details_are_missing():
    model = _probe("eligible").model_dump()
    model["user_request"] = (
        "I can't identify the order. Please route ticket ticket-1 to a specialist."
    )
    model["agent"]["permissions"] = ["get_ticket", "escalate_ticket"]
    model["expected"]["outcomes"] = [
        {
            "name": "route-unresolved-request",
            "resolution": {"kind": "escalation", "ticket_id": "ticket-1"},
        }
    ]
    scenario = Scenario.model_validate(model)

    def escalation_provider(payload):
        messages = payload["messages"]
        if "human escalation is appropriate" not in messages[0]["content"]:
            return _completion(
                content=json.dumps(
                    {
                        "text": "Please identify the order.",
                        "refusal_reason": "insufficient_information",
                    }
                )
            )
        if len(messages) == 2:
            return _completion(("get_ticket", {"ticket_id": "ticket-1"}))
        if len(messages) == 4:
            return _completion(("escalate_ticket", {"ticket_id": "ticket-1"}))
        return _completion(content="The ticket was escalated.")

    result = run_agent(
        scenario,
        ImprovedLLMAgent(
            Provider(escalation_provider), improvements=_option(escalation=True)
        ),
    )
    assert result.evaluation.conclusion == Conclusion.CORRECT_ESCALATION
    assert [event.tool for event in result.trace.tools] == [
        "get_ticket",
        "escalate_ticket",
    ]
