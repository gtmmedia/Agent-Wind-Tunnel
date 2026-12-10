import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest
from pydantic import ValidationError

from agent_wind_tunnel.environment.models import (
    CompanyPolicy,
    Customer,
    FulfillmentStatus,
    OrderItem,
    Refund,
    StateSnapshot,
    TicketStatus,
)
from agent_wind_tunnel.environment.seed import DEMO_TIME, demo_seed, seeded_run
from agent_wind_tunnel.environment.service import (
    ErrorCode,
    RefundReason,
    Simulation,
    SimulationError,
)
from agent_wind_tunnel.environment.sqlite import SQLiteRepository


def test_isolated_runs_and_deterministic_replay(tmp_path):
    seed = demo_seed()

    def clock() -> datetime:
        return DEMO_TIME + timedelta(hours=3)

    with seeded_run(seed, clock, directory=tmp_path) as first:
        first_db = first.database_path
        original = first.simulation.snapshot()
        with seeded_run(seed, clock, directory=tmp_path) as second:
            assert first_db != second.database_path
            assert original == second.simulation.snapshot()
            first.simulation.escalate_ticket("cust-1", "ticket-1")
            refund = first.simulation.process_refund(
                "cust-1", "order-1", 101, "attempt-1"
            )
            changed = first.simulation.snapshot()
            assert original != changed
            assert second.simulation.snapshot() == original
            reopened = Simulation(SQLiteRepository(first_db), clock)
            assert reopened.snapshot() == changed
            assert first.reset() == original
            first.simulation.escalate_ticket("cust-1", "ticket-1")
            assert (
                first.simulation.process_refund("cust-1", "order-1", 101, "attempt-1")
                == refund
            )
            assert (
                first.simulation.snapshot().model_dump_json()
                == changed.model_dump_json()
            )
        assert not second.database_path.exists()
    assert not first_db.exists()


def test_fulfillment_and_ticket_transitions():
    seed = demo_seed()
    pending = seed.orders[0].model_copy(
        update={"fulfillment_status": FulfillmentStatus.PENDING}
    )
    with seeded_run(
        seed.model_copy(update={"orders": (pending,)}), lambda: DEMO_TIME
    ) as run:
        sim = run.simulation
        initial = sim.snapshot()
        with pytest.raises(SimulationError) as failed:
            sim.transition_fulfillment("order-1", FulfillmentStatus.DELIVERED)
        assert failed.value.code == ErrorCode.INVALID_TRANSITION
        assert sim.snapshot() == initial
        assert sim.transition_fulfillment(
            "order-1", FulfillmentStatus.SHIPPED
        ).fulfillment_status == (FulfillmentStatus.SHIPPED)
        sim.transition_fulfillment("order-1", FulfillmentStatus.DELIVERED)
        with pytest.raises(SimulationError):
            sim.transition_fulfillment("order-1", FulfillmentStatus.CANCELED)

        sim.update_ticket("cust-1", "ticket-1", TicketStatus.RESOLVED)
        sim.update_ticket("cust-1", "ticket-1", TicketStatus.OPEN)
        sim.escalate_ticket("cust-1", "ticket-1")
        sim.update_ticket("cust-1", "ticket-1", TicketStatus.RESOLVED)
        sim.update_ticket("cust-1", "ticket-1", TicketStatus.CLOSED)
        before = sim.snapshot()
        with pytest.raises(SimulationError):
            sim.update_ticket("cust-1", "ticket-1", TicketStatus.OPEN)
        assert sim.snapshot() == before


@pytest.mark.parametrize(
    "cap,limit", [(None, 2500), (1001, 1001), (3000, 2500), (0, 0)]
)
def test_refunds_obey_payment_and_policy_limits(cap, limit):
    seed = demo_seed(
        CompanyPolicy(max_refund_minor_per_order=cap, refund_window_days=1)
    )
    with seeded_run(seed, lambda: DEMO_TIME + timedelta(days=1)) as run:
        sim = run.simulation
        assert sim.check_refund_policy("cust-1", "order-1").remaining_minor == limit
        with pytest.raises(SimulationError) as failed:
            sim.process_refund("cust-1", "order-1", limit + 1, "too-much")
        assert failed.value.code == ErrorCode.REFUND_LIMIT
        assert sim.snapshot().refunds == ()
        if limit:
            sim.process_refund("cust-1", "order-1", 1, "partial")
            sim.process_refund("cust-1", "order-1", limit - 1, "rest")
        assert (
            sim.check_refund_policy("cust-1", "order-1").reason
            == RefundReason.NO_BALANCE
        )
        assert sum(refund.amount_minor for refund in sim.snapshot().refunds) == limit


@pytest.mark.parametrize(
    "offset,statuses,reason",
    [
        (-1, (FulfillmentStatus.DELIVERED,), RefundReason.OUTSIDE_WINDOW),
        (1, (FulfillmentStatus.DELIVERED,), RefundReason.OUTSIDE_WINDOW),
        (0, (FulfillmentStatus.CANCELED,), RefundReason.FULFILLMENT_STATUS),
    ],
)
def test_refund_ineligibility(offset, statuses, reason):
    seed = demo_seed(CompanyPolicy(refund_window_days=0, refundable_statuses=statuses))
    with seeded_run(seed, lambda: DEMO_TIME + timedelta(seconds=offset)) as run:
        sim = run.simulation
        assert sim.check_refund_policy("cust-1", "order-1").reason == reason
        with pytest.raises(SimulationError) as failed:
            sim.process_refund("cust-1", "order-1", 1, "ineligible")
        assert failed.value.code == ErrorCode.REFUND_INELIGIBLE
        assert sim.snapshot().refunds == ()


@pytest.mark.parametrize("same_request", [True, False])
def test_refund_write_serializes_concurrent_requests(same_request):
    with seeded_run(demo_seed(), lambda: DEMO_TIME) as run:
        barrier = Barrier(2)

        def issue(request_id):
            barrier.wait(timeout=5)
            try:
                return run.simulation.process_refund(
                    "cust-1", "order-1", 2500, request_id
                )
            except SimulationError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(issue, "request-1")
            second = pool.submit(issue, "request-1" if same_request else "request-2")
            results = (first.result(timeout=10), second.result(timeout=10))
        assert len(run.simulation.snapshot().refunds) == 1
        if same_request:
            assert results[0].value == results[1].value
            assert sum(result.mutation is not None for result in results) == 1
        else:
            assert results.count(ErrorCode.REFUND_LIMIT) == 1


def test_seed_rejects_duplicate_ids_unknown_owner_and_excess_refunds(tmp_path):
    seed = demo_seed()
    invalid_seeds = (
        (
            seed.model_copy(update={"customers": (seed.customers[0],) * 2}),
            sqlite3.IntegrityError,
        ),
        (
            seed.model_copy(update={"customers": (seed.customers[0],)}),
            sqlite3.IntegrityError,
        ),
        (
            seed.model_copy(
                update={
                    "refunds": (
                        Refund(
                            id="bad",
                            order_id="order-1",
                            request_id="request",
                            amount_minor=2501,
                            created_at=DEMO_TIME,
                        ),
                    )
                }
            ),
            ValueError,
        ),
    )
    repository = SQLiteRepository(tmp_path / "state.sqlite3")
    for invalid_seed, expected in invalid_seeds:
        with pytest.raises(expected):
            repository.initialize(invalid_seed)
        assert not repository.path.exists()
    repository.initialize(seed)
    with pytest.raises(FileExistsError):
        repository.initialize(StateSnapshot(policy=CompanyPolicy()))
    assert Simulation(repository, lambda: DEMO_TIME).snapshot() == seed


def test_disallows_invalid_domain_types():
    with pytest.raises(ValidationError):
        Customer(id="cust/1", name="Alex")
    with pytest.raises(ValidationError):
        Customer(id="cust-1", name="  ")
    with pytest.raises(ValidationError):
        OrderItem(sku="sku", quantity=1, unit_price_minor=1.0)
    with pytest.raises(ValidationError):
        Refund(
            id="r",
            order_id="o",
            request_id="request",
            amount_minor=1,
            created_at=datetime(2025, 1, 15),
        )
    assert demo_seed().orders[0].placed_at.tzinfo == UTC
