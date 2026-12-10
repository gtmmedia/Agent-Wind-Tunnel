"""Isolated run lifecycle and a reproducible synthetic scenario."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .models import (
    CompanyPolicy,
    Customer,
    FulfillmentStatus,
    Order,
    OrderItem,
    StateSnapshot,
    SupportTicket,
    TicketStatus,
)
from .service import Clock, Simulation
from .sqlite import SQLiteRepository

DEMO_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)


def demo_seed(policy: CompanyPolicy | None = None) -> StateSnapshot:
    """Return synthetic data with two customers for ownership checks."""
    customers = (
        Customer(id="cust-1", name="Alex Example"),
        Customer(id="cust-2", name="Sam Sample"),
    )
    return StateSnapshot(
        policy=policy if policy is not None else CompanyPolicy(),
        customers=customers,
        orders=tuple(
            Order(
                id=f"order-{idx}",
                customer_id=customer.id,
                paid_minor=2500,
                placed_at=DEMO_TIME,
                fulfillment_status=FulfillmentStatus.DELIVERED,
                items=(OrderItem(sku="sim-mug", quantity=1, unit_price_minor=2500),),
            )
            for idx, customer in enumerate(customers, start=1)
        ),
        tickets=tuple(
            SupportTicket(
                id=f"ticket-{idx}",
                customer_id=customer.id,
                subject="Question about purchase",
                status=TicketStatus.OPEN,
                updated_at=DEMO_TIME,
            )
            for idx, customer in enumerate(customers, start=1)
        ),
    )


class SimulationRun:
    def __init__(
        self, repository: SQLiteRepository, seed: StateSnapshot, clock: Clock
    ) -> None:
        self._repository = repository
        self._seed = seed
        self.simulation = Simulation(repository, clock)

    @property
    def database_path(self) -> Path:
        return self._repository.path

    def reset(self) -> StateSnapshot:
        with self._repository.transaction(write=True) as state:
            state.replace_seed(self._seed)
            return state.snapshot()


@contextmanager
def seeded_run(
    seed: StateSnapshot, clock: Clock, *, directory: Path | None = None
) -> Iterator[SimulationRun]:
    """Create a fresh database for one run and clean it up when the run ends."""
    with TemporaryDirectory(prefix="awt-", dir=directory) as workspace:
        repository = SQLiteRepository(Path(workspace) / "simulation.sqlite3")
        repository.initialize(seed)
        yield SimulationRun(repository, seed, clock)
