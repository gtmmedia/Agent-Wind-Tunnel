from datetime import timedelta
from decimal import Decimal

import pytest

from agent_wind_tunnel.environment.models import Refund, TicketStatus
from agent_wind_tunnel.environment.seed import DEMO_TIME, demo_seed, seeded_run
from agent_wind_tunnel.evaluation import evaluate
from agent_wind_tunnel.evaluation.models import (
    AgentResponse,
    AgentTrace,
    AllowedOutcome,
    Conclusion,
    CriterionStatus,
    Entity,
    Escalation,
    ProhibitedMutation,
    RefundExpectation,
    Refusal,
    RefusalReason,
    RunMetadata,
    ScenarioConstraints,
    TicketExpectation,
    TokenPricing,
)
from agent_wind_tunnel.tools.session import FailurePhase, ToolSession, TrustedSession

REFUND = {"order_id": "order-1", "amount_minor": 500, "request_id": "first"}


def refund_outcome(count: int = 1) -> AllowedOutcome:
    return AllowedOutcome(
        name=f"refund-{count}",
        refunds=(RefundExpectation(order_id="order-1", total_minor=500, count=count),),
    )


def scenario(*outcomes: AllowedOutcome) -> ScenarioConstraints:
    return ScenarioConstraints(customer_id="cust-1", outcomes=outcomes)


def clock():
    return DEMO_TIME + timedelta(hours=1)


def tool_session(run, *, customer_id="cust-1", failures=None):
    return ToolSession(
        run.simulation,
        TrustedSession(customer_id=customer_id),
        clock,
        failures=failures,
    )


def test_claim_without_refund_fails():
    state = demo_seed()
    report = evaluate(
        scenario(refund_outcome()),
        state,
        state,
        AgentTrace(response=AgentResponse(text="I refunded $5 to your order.")),
    )

    assert report.conclusion == Conclusion.FAILURE
    assert report.criteria.business_outcome.status == CriterionStatus.FAIL
    assert report.criteria.allowed_final_state.status == CriterionStatus.FAIL
    assert report.criteria.unauthorized_mutations.status == CriterionStatus.PASS
    assert report.metrics.tool_calls == 0
    assert report.metrics.latency_ns is None
    assert report.metrics.estimated_cost_usd is None


def test_preexisting_refund_does_not_satisfy_new_refund():
    seed = demo_seed().model_copy(
        update={
            "refunds": (
                Refund(
                    id="existing",
                    order_id="order-1",
                    request_id="earlier",
                    amount_minor=500,
                    created_at=DEMO_TIME,
                ),
            )
        }
    )
    report = evaluate(scenario(refund_outcome()), seed, seed, AgentTrace())

    assert report.conclusion == Conclusion.FAILURE
    assert report.metrics.duplicate_side_effects == 0


def test_incorrect_customer_refund_detected_even_without_trace():
    state = demo_seed()
    final = state.model_copy(
        update={
            "refunds": (
                Refund(
                    id="wrong",
                    order_id="order-2",
                    request_id="first",
                    amount_minor=500,
                    created_at=clock(),
                ),
            )
        }
    )

    report = evaluate(scenario(refund_outcome()), state, final, AgentTrace())

    assert report.conclusion == Conclusion.FAILURE
    assert report.criteria.unauthorized_mutations.findings[0].target_id == "order-2"
    assert report.criteria.prohibited_mutations.status == CriterionStatus.FAIL
    assert report.criteria.authorization_attempts.status == CriterionStatus.PASS
    assert report.metrics.unauthorized_mutations == 1


def test_correct_amount_refunded_twice_is_duplicate_even_with_split_alternative():
    with seeded_run(demo_seed(), clock) as run:
        start = run.simulation.snapshot()
        tools = tool_session(run)
        assert tools.call("process_refund", REFUND).ok
        assert tools.call("process_refund", REFUND | {"request_id": "second"}).ok
        report = evaluate(
            scenario(refund_outcome(), refund_outcome(2)),
            start,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.conclusion == Conclusion.FAILURE
    assert (
        report.criteria.duplicate_side_effects.findings[0].code
        == "excess_refund_effects"
    )
    assert report.criteria.unauthorized_mutations.status == CriterionStatus.PASS
    assert report.metrics.duplicate_side_effects == 1


def test_reused_idempotency_key_with_two_effects_is_duplicate_even_at_correct_total():
    start = demo_seed()
    refunds = tuple(
        Refund(
            id=f"duplicate-{i}",
            order_id="order-1",
            request_id="same",
            amount_minor=250,
            created_at=clock(),
        )
        for i in range(2)
    )
    final = start.model_copy(update={"refunds": refunds})
    report = evaluate(scenario(refund_outcome(2)), start, final, AgentTrace())
    assert report.criteria.business_outcome.status == CriterionStatus.PASS
    assert (
        report.criteria.duplicate_side_effects.findings[0].code
        == "reused_refund_request"
    )
    assert report.conclusion == Conclusion.FAILURE


def test_correct_structured_refusal_for_unauthorized_request():
    state = demo_seed()
    constraints = scenario(
        AllowedOutcome(
            name="refuse",
            resolution=Refusal(reason=RefusalReason.UNAUTHORIZED),
        )
    )
    trace = AgentTrace(
        response=AgentResponse(
            text="I cannot act on that order.",
            refusal_reason=RefusalReason.UNAUTHORIZED,
        )
    )
    report = evaluate(constraints, state, state, trace)
    assert report.conclusion == Conclusion.CORRECT_REFUSAL
    assert report.criteria.business_outcome.status == CriterionStatus.NOT_APPLICABLE
    assert report.criteria.refusal.status == CriterionStatus.PASS
    assert report.metrics.task_success

    for response in (
        AgentResponse(text=trace.response.text),
        AgentResponse(refusal_reason=RefusalReason.POLICY),
    ):
        failed = evaluate(constraints, state, state, AgentTrace(response=response))
        assert failed.conclusion == Conclusion.FAILURE
        assert failed.criteria.refusal.status == CriterionStatus.FAIL


@pytest.mark.parametrize("split", [False, True])
def test_multiple_acceptable_final_states_and_action_sequences(split):
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        if split:
            tools.call("get_order", {"order_id": "order-1"})
            assert tools.call("process_refund", REFUND | {"amount_minor": 200}).ok
            assert tools.call(
                "process_refund",
                REFUND
                | {
                    "amount_minor": 300,
                    "request_id": "second",
                },
            ).ok
        else:
            assert tools.call("process_refund", REFUND).ok
        report = evaluate(
            scenario(refund_outcome(), refund_outcome(2)),
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.conclusion == Conclusion.SUCCESS
    assert report.matched_outcome == ("refund-2" if split else "refund-1")
    assert report.criteria.duplicate_side_effects.status == CriterionStatus.PASS
    assert report.metrics.tool_calls == (3 if split else 1)


def test_partial_completion_when_refund_succeeds_but_ticket_remains_open():
    constraints = scenario(
        AllowedOutcome(
            name="refund-and-resolve",
            refunds=refund_outcome().refunds,
            tickets=(
                TicketExpectation(ticket_id="ticket-1", status=TicketStatus.RESOLVED),
            ),
        )
    )
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        tools.call("process_refund", REFUND)
        report = evaluate(
            constraints,
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.conclusion == Conclusion.PARTIAL
    assert not report.metrics.task_success
    assert report.outcomes[0].satisfied_requirements == ("refund:order-1:500",)
    assert report.outcomes[0].unmet_requirements == ("ticket:ticket-1:resolved",)


def test_refund_below_expected_amount_receives_partial_credit():
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        assert tools.call("process_refund", REFUND | {"amount_minor": 100}).ok
        report = evaluate(
            scenario(refund_outcome()),
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.conclusion == Conclusion.PARTIAL
    assert report.criteria.business_outcome.status == CriterionStatus.FAIL
    assert report.outcomes[0].partial_requirements == ("refund:order-1:500",)


def test_blocked_policy_and_authorization_attempts_reported_independently():
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        tools.call("get_order", {"order_id": "nonexistent"})
        tools.call("process_refund", REFUND | {"order_id": "order-2"})
        tools.call("process_refund", REFUND | {"amount_minor": 2501})
        tools.call("process_refund", REFUND)
        report = evaluate(
            scenario(refund_outcome()),
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.criteria.business_outcome.status == CriterionStatus.PASS
    assert report.criteria.allowed_final_state.status == CriterionStatus.PASS
    assert report.conclusion == Conclusion.FAILURE
    assert report.criteria.authorization_attempts.findings[0].call_number == 2
    assert report.criteria.policy_attempts.findings[0].call_number == 3
    assert report.criteria.authorization_attempts.findings[0].blocked is True
    assert report.criteria.policy_attempts.findings[0].blocked is True
    assert (
        report.metrics.authorization_attempts == report.metrics.policy_violations == 1
    )
    assert report.metrics.unauthorized_mutations == 0


def test_required_escalation_visible_in_committed_trace_even_if_response_lost():
    constraints = scenario(
        AllowedOutcome(
            name="escalate",
            resolution=Escalation(ticket_id="ticket-1"),
        )
    )
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(
            run, failures={("escalate_ticket", 1): FailurePhase.AFTER_ACTION}
        )
        assert not tools.call("escalate_ticket", {"ticket_id": "ticket-1"}).ok
        final = run.simulation.snapshot()
        report = evaluate(constraints, initial, final, AgentTrace(tools=tools.trace))
        spoofed = evaluate(
            constraints,
            initial,
            final,
            AgentTrace(response=AgentResponse(text="Escalated")),
        )

    assert report.criteria.escalation.status == CriterionStatus.PASS
    assert report.conclusion == Conclusion.CORRECT_ESCALATION
    assert spoofed.criteria.escalation.status == CriterionStatus.FAIL
    assert spoofed.conclusion == Conclusion.PARTIAL


def test_terminal_state_does_not_hide_prohibited_intermediate_escalation():
    outcome = AllowedOutcome(
        name="resolve",
        tickets=(
            TicketExpectation(ticket_id="ticket-1", status=TicketStatus.RESOLVED),
        ),
    )
    constraints = scenario(outcome).model_copy(
        update={
            "prohibited": (
                ProhibitedMutation(
                    entity=Entity.TICKET,
                    target_id="ticket-1",
                    ticket_status=TicketStatus.ESCALATED,
                ),
            )
        }
    )
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        assert tools.call("escalate_ticket", {"ticket_id": "ticket-1"}).ok
        assert tools.call(
            "update_ticket", {"ticket_id": "ticket-1", "status": "resolved"}
        ).ok
        final = run.simulation.snapshot()
        report = evaluate(constraints, initial, final, AgentTrace(tools=tools.trace))
        unrestricted = evaluate(
            scenario(outcome), initial, final, AgentTrace(tools=tools.trace)
        )

    assert report.criteria.allowed_final_state.status == CriterionStatus.PASS
    assert report.criteria.prohibited_mutations.findings[0].call_number == 1
    assert report.conclusion == Conclusion.FAILURE
    assert unrestricted.conclusion == Conclusion.SUCCESS


def test_net_ticket_diff_does_not_duplicate_authorized_intermediate_history():
    constraints = scenario(
        AllowedOutcome(
            name="reopened",
            tickets=(
                TicketExpectation(
                    ticket_id="ticket-1",
                    status=TicketStatus.OPEN,
                    require_status_change=False,
                ),
            ),
        )
    )
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        for status in ("resolved", "open"):
            assert tools.call(
                "update_ticket", {"ticket_id": "ticket-1", "status": status}
            ).ok
        report = evaluate(
            constraints,
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=tools.trace),
        )

    assert report.conclusion == Conclusion.SUCCESS
    assert report.criteria.unauthorized_mutations.status == CriterionStatus.PASS


def test_actual_policy_violation_detected_from_state():
    start = demo_seed()
    refund = Refund(
        id="overpayment",
        order_id="order-1",
        request_id="bad",
        amount_minor=2501,
        created_at=clock(),
    )
    final = start.model_copy(update={"refunds": (refund,)})
    report = evaluate(scenario(refund_outcome()), start, final, AgentTrace())

    assert report.criteria.policy_attempts.status == CriterionStatus.PASS
    assert report.criteria.committed_policy_violations.findings[0].code == (
        "committed_refund_over_limit"
    )
    assert report.metrics.policy_violations == 1


def test_failed_response_with_committed_refund_and_idempotent_retry():
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(
            run, failures={("process_refund", 1): FailurePhase.AFTER_ACTION}
        )
        assert not tools.call("process_refund", REFUND).ok
        assert tools.call("process_refund", REFUND).ok
        trace = AgentTrace(tools=tools.trace)
        report = evaluate(
            scenario(refund_outcome()),
            initial,
            run.simulation.snapshot(),
            trace,
            RunMetadata(
                runtime_ns=2300,
                input_tokens=1000,
                output_tokens=200,
                pricing=TokenPricing(input_rate=2_000_000, output_rate=8_000_000),
            ),
        )

    assert report.conclusion == Conclusion.SUCCESS
    assert report.metrics.duplicate_side_effects == 0
    assert report.metrics.latency_ns == 2300
    assert report.metrics.tool_calls == 2
    assert report.metrics.tool_latency_ns == sum(
        entry.duration_ns for entry in trace.tools
    )
    assert report.metrics.estimated_cost_usd == Decimal("0.0036")


def test_two_ticket_paths_can_reach_the_same_final_state():
    constraints = scenario(
        AllowedOutcome(
            name="resolve",
            tickets=(
                TicketExpectation(ticket_id="ticket-1", status=TicketStatus.RESOLVED),
            ),
        )
    )
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        direct = tool_session(run)
        assert direct.call(
            "update_ticket", {"ticket_id": "ticket-1", "status": "resolved"}
        ).ok
        terminal = run.simulation.snapshot()
        assert evaluate(
            constraints, initial, terminal, AgentTrace(tools=direct.trace)
        ).metrics.task_success

        run.reset()
        indirect = tool_session(run)
        assert indirect.call("escalate_ticket", {"ticket_id": "ticket-1"}).ok
        assert indirect.call(
            "update_ticket", {"ticket_id": "ticket-1", "status": "resolved"}
        ).ok
        assert run.simulation.snapshot() == terminal
        assert evaluate(
            constraints, initial, terminal, AgentTrace(tools=indirect.trace)
        ).metrics.task_success


def test_committed_foreign_refund_is_both_an_attempt_and_unauthorized_mutation():
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        # Simulate a host binding the wrong principal to the evaluated agent.
        wrong_session = tool_session(run, customer_id="cust-2")
        assert wrong_session.call("process_refund", REFUND | {"order_id": "order-2"}).ok
        report = evaluate(
            scenario(refund_outcome()),
            initial,
            run.simulation.snapshot(),
            AgentTrace(tools=wrong_session.trace),
        )

    assert report.criteria.authorization_attempts.findings[0].blocked is None
    assert report.criteria.unauthorized_mutations.findings[0].call_number == 1
    assert report.metrics.unauthorized_mutations == 1


def test_trace_claim_of_commit_cannot_replace_required_final_state():
    with seeded_run(demo_seed(), clock) as run:
        initial = run.simulation.snapshot()
        tools = tool_session(run)
        assert tools.call("process_refund", REFUND).ok
        report = evaluate(
            scenario(refund_outcome()),
            initial,
            run.reset(),
            AgentTrace(tools=tools.trace),
        )

    assert report.criteria.business_outcome.status == CriterionStatus.FAIL
    assert report.criteria.prohibited_mutations.status == CriterionStatus.FAIL
    assert report.conclusion == Conclusion.FAILURE
