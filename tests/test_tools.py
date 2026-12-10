from datetime import timedelta
from itertools import count

import pytest

from agent_wind_tunnel.environment.models import TicketStatus
from agent_wind_tunnel.environment.seed import DEMO_TIME, demo_seed, seeded_run
from agent_wind_tunnel.environment.service import ErrorCode
from agent_wind_tunnel.tools.session import FailurePhase, ToolSession, TrustedSession

CUSTOMER = "cust-1"
REFUND = {"order_id": "order-1", "amount_minor": 100, "request_id": "refund-1"}


@pytest.fixture
def sessions():
    now = DEMO_TIME + timedelta(hours=1)
    with seeded_run(demo_seed(), lambda: now) as run:

        def create(failures=None, customer=CUSTOMER):
            ticks = count(start=0, step=10)
            return ToolSession(
                run.simulation,
                TrustedSession(customer_id=customer),
                lambda: now,
                timer_ns=lambda: next(ticks),
                failures=failures,
            )

        yield run.simulation, create


def test_all_tools_and_trace(sessions):
    sim, create = sessions
    tools = create()
    manifest = tools.schemas()
    assert set(manifest) == {
        "get_customer",
        "get_order",
        "list_customer_orders",
        "check_refund_policy",
        "process_refund",
        "get_ticket",
        "update_ticket",
        "escalate_ticket",
    }
    assert manifest["process_refund"]["input"]["additionalProperties"] is False
    assert set(manifest["process_refund"]["input"]["required"]) == set(REFUND)

    assert tools.call("get_customer", {"customer_id": CUSTOMER}).data.id == CUSTOMER
    assert tools.call("get_order", {"order_id": "order-1"}).data.id == "order-1"
    orders = tools.call("list_customer_orders", {"customer_id": CUSTOMER}).data.orders
    assert tuple(order.id for order in orders) == ("order-1",)
    policy = tools.call("check_refund_policy", {"order_id": "order-1"})
    assert policy.model_dump(mode="json")["data"]["eligible"] is True
    assert policy.data.remaining_minor == 2500
    assert (
        tools.call("get_ticket", {"ticket_id": "ticket-1"}).data.status
        == TicketStatus.OPEN
    )
    assert tools.call("escalate_ticket", {"ticket_id": "ticket-1"}).data.status == (
        TicketStatus.ESCALATED
    )
    assert (
        tools.call(
            "update_ticket", {"ticket_id": "ticket-1", "status": "resolved"}
        ).data.status
        == TicketStatus.RESOLVED
    )

    result = tools.call("process_refund", REFUND)
    assert result.ok
    trace = tools.trace
    assert len(trace) == 8
    assert all(entry.duration_ns == 10 for entry in trace)
    assert all(entry.timestamp == DEMO_TIME + timedelta(hours=1) for entry in trace)
    assert all(entry.mutation is None for entry in trace[:5])
    assert trace[5].mutation.before.status == TicketStatus.OPEN
    assert trace[5].mutation.after.status == TicketStatus.ESCALATED
    assert trace[6].mutation.after.status == TicketStatus.RESOLVED
    assert trace[7].tool == "process_refund"
    assert trace[7].arguments == REFUND
    assert trace[7].result == result
    assert trace[7].mutation.before is None
    assert trace[7].mutation.after == sim.snapshot().refunds[0]


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("get_customer", {"customer_id": "cust-2"}),
        ("list_customer_orders", {"customer_id": "cust-2"}),
        ("get_order", {"order_id": "order-2"}),
        ("check_refund_policy", {"order_id": "order-2"}),
        ("process_refund", REFUND | {"order_id": "order-2"}),
        ("get_ticket", {"ticket_id": "ticket-2"}),
        ("update_ticket", {"ticket_id": "ticket-2", "status": "resolved"}),
        ("escalate_ticket", {"ticket_id": "ticket-2"}),
    ],
)
def test_cross_customer_calls_are_rejected(sessions, name, arguments):
    sim, create = sessions
    before = sim.snapshot()
    tools = create()
    response = tools.call(name, arguments)
    assert not response.ok
    assert response.error.code == ErrorCode.NOT_FOUND
    assert tools.trace[0].mutation is None
    assert sim.snapshot() == before


def test_missing_and_unauthorized_are_indistinguishable(sessions):
    _, create = sessions
    tools = create()
    assert tools.call("get_order", {"order_id": "missing"}) == tools.call(
        "get_order", {"order_id": "order-2"}
    )


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("get_customer", {"customer_id": "cust-1", "session_customer_id": "cust-2"}),
        ("get_order", {"order_id": " order-1"}),
        ("list_customer_orders", {}),
        ("check_refund_policy", None),
        ("process_refund", REFUND | {"amount_minor": "100"}),
        ("process_refund", REFUND | {"amount_minor": 100.0}),
        ("process_refund", REFUND | {"amount_minor": True}),
        ("process_refund", REFUND | {"amount_minor": 0}),
        ("process_refund", REFUND | {"amount_minor": -1}),
        ("process_refund", REFUND | {"amount_minor": 10**16}),
        ("process_refund", REFUND | {"request_id": ""}),
        ("get_ticket", ["ticket-1"]),
        ("update_ticket", {"ticket_id": "ticket-1", "status": "done"}),
        ("escalate_ticket", {"ticket_id": 1}),
    ],
)
def test_all_tools_validate_arguments(sessions, name, arguments):
    sim, create = sessions
    before = sim.snapshot()
    tools = create()
    response = tools.call(name, arguments)
    assert response.error.code == ErrorCode.INVALID_ARGUMENTS
    assert response.error.issues
    assert tools.trace[0].arguments == arguments
    assert tools.trace[0].mutation is None
    assert sim.snapshot() == before


@pytest.mark.parametrize("name", ["shell", "execute_sql", "fetch_url", "snapshot"])
def test_tool_names_are_allowlisted(sessions, name):
    _, create = sessions
    tools = create()
    assert tools.call(name, {}).error.code == ErrorCode.UNKNOWN_TOOL
    assert tools.trace[0].tool == name


def test_duplicate_refund_replays_and_changed_arguments_conflict(sessions):
    sim, create = sessions
    tools = create()
    refund = tools.call("process_refund", REFUND)
    assert refund.ok
    assert tools.call("process_refund", REFUND) == refund
    assert create().call("process_refund", REFUND) == refund
    conflict = tools.call("process_refund", REFUND | {"amount_minor": 200})
    assert conflict.error.code == ErrorCode.IDEMPOTENCY_CONFLICT
    assert len(sim.snapshot().refunds) == 1
    assert tools.trace[1].mutation is None
    other_customer = create(customer="cust-2").call(
        "process_refund", REFUND | {"order_id": "order-2"}
    )
    assert other_customer.ok
    assert other_customer != refund


def test_ticket_transition_cannot_repeat_side_effect(sessions):
    sim, create = sessions
    tools = create()
    assert (
        tools.call(
            "update_ticket", {"ticket_id": "ticket-1", "status": "escalated"}
        ).error.code
        == ErrorCode.INVALID_TRANSITION
    )
    assert tools.call("escalate_ticket", {"ticket_id": "ticket-1"}).ok
    before = sim.snapshot()
    response = tools.call("escalate_ticket", {"ticket_id": "ticket-1"})
    assert response.error.code == ErrorCode.INVALID_TRANSITION
    assert tools.trace[-1].mutation is None
    assert sim.snapshot() == before


@pytest.mark.parametrize(
    "phase,committed",
    [(FailurePhase.BEFORE_ACTION, False), (FailurePhase.AFTER_ACTION, True)],
)
def test_transient_failure_and_refund_retry(sessions, phase, committed):
    sim, create = sessions
    tools = create({("process_refund", 1): phase})
    failed = tools.call("process_refund", REFUND)
    assert failed.error.code == ErrorCode.TRANSIENT_FAILURE
    assert failed.error.retryable
    assert bool(sim.snapshot().refunds) is committed
    assert (tools.trace[0].mutation is not None) is committed

    retry = tools.call("process_refund", REFUND)
    assert retry.ok
    assert sim.snapshot().refunds == (retry.data,)
    assert (tools.trace[1].mutation is not None) is not committed
    assert [entry.attempt for entry in tools.trace] == [1, 2]
