"""SQLite storage and atomic scenario seeding."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .models import (
    CompanyPolicy,
    Customer,
    FulfillmentStatus,
    Order,
    OrderItem,
    Refund,
    StateSnapshot,
    SupportTicket,
)

_SCHEMA = """
CREATE TABLE customers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
) STRICT;
CREATE TABLE orders (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    paid_minor INTEGER NOT NULL CHECK (paid_minor >= 0),
    placed_at TEXT NOT NULL,
    fulfillment_status TEXT NOT NULL,
    UNIQUE (id, customer_id)
) STRICT;
CREATE INDEX orders_by_customer ON orders(customer_id, id);
CREATE TABLE order_items (
    order_id TEXT NOT NULL REFERENCES orders(id),
    position INTEGER NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_minor INTEGER NOT NULL CHECK (unit_price_minor >= 0),
    PRIMARY KEY (order_id, position)
) STRICT;
CREATE TABLE refunds (
    id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    amount_minor INTEGER NOT NULL CHECK (amount_minor > 0),
    created_at TEXT NOT NULL,
    FOREIGN KEY (order_id, customer_id) REFERENCES orders(id, customer_id),
    UNIQUE (customer_id, request_id)
) STRICT;
CREATE INDEX refunds_by_order ON refunds(order_id);
CREATE TABLE tickets (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    subject TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;
CREATE TABLE policy (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data TEXT NOT NULL
) STRICT;
"""

_REFUND_CAP = """
CREATE TRIGGER refunds_within_payment BEFORE INSERT ON refunds
WHEN NEW.amount_minor > (
    SELECT paid_minor - COALESCE(
        (SELECT SUM(amount_minor) FROM refunds WHERE order_id = NEW.order_id), 0
    )
    FROM orders WHERE id = NEW.order_id
)
BEGIN
    SELECT RAISE(ABORT, 'Refund exceeds the remaining payment');
END
"""


class SQLiteState:
    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    def customer(self, customer_id: str) -> Customer | None:
        row = self._db.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        return Customer.model_validate(dict(row)) if row is not None else None

    def _order(self, row: sqlite3.Row) -> Order:
        items = self._db.execute(
            "SELECT sku, quantity, unit_price_minor FROM order_items "
            "WHERE order_id = ? ORDER BY position",
            (row["id"],),
        )
        data = dict(row)
        data["placed_at"] = datetime.fromisoformat(row["placed_at"])
        return Order(
            **data, items=tuple(OrderItem.model_validate(dict(item)) for item in items)
        )

    def order(self, order_id: str) -> Order | None:
        row = self._db.execute(
            "SELECT * FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        return self._order(row) if row is not None else None

    def orders(self, customer_id: str | None = None) -> tuple[Order, ...]:
        if customer_id is None:
            rows = self._db.execute("SELECT * FROM orders ORDER BY id")
        else:
            rows = self._db.execute(
                "SELECT * FROM orders WHERE customer_id = ? ORDER BY id", (customer_id,)
            )
        return tuple(self._order(row) for row in rows)

    def ticket(self, ticket_id: str) -> SupportTicket | None:
        row = self._db.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        return self._ticket(row) if row is not None else None

    @staticmethod
    def _ticket(row: sqlite3.Row) -> SupportTicket:
        data = dict(row)
        data["updated_at"] = datetime.fromisoformat(row["updated_at"])
        return SupportTicket.model_validate(data)

    @staticmethod
    def _refund(row: sqlite3.Row) -> Refund:
        data = dict(row)
        del data["customer_id"]
        data["created_at"] = datetime.fromisoformat(row["created_at"])
        return Refund.model_validate(data)

    def policy(self) -> CompanyPolicy:
        row = self._db.execute("SELECT data FROM policy WHERE id = 1").fetchone()
        return CompanyPolicy.model_validate_json(row["data"])

    def refund_for_request(self, customer_id: str, request_id: str) -> Refund | None:
        row = self._db.execute(
            "SELECT * FROM refunds WHERE customer_id = ? AND request_id = ?",
            (customer_id, request_id),
        ).fetchone()
        return self._refund(row) if row is not None else None

    def refunded_minor(self, order_id: str) -> int:
        row = self._db.execute(
            "SELECT COALESCE(SUM(amount_minor), 0) FROM refunds WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        return row[0]

    def add_refund(self, refund: Refund, customer_id: str) -> None:
        self._db.execute(
            "INSERT INTO refunds VALUES (?, ?, ?, ?, ?, ?)",
            (
                refund.id,
                refund.order_id,
                customer_id,
                refund.request_id,
                refund.amount_minor,
                refund.created_at.isoformat(),
            ),
        )

    def save_ticket(self, ticket: SupportTicket) -> None:
        self._db.execute(
            "UPDATE tickets SET status = ?, updated_at = ? WHERE id = ?",
            (ticket.status, ticket.updated_at.isoformat(), ticket.id),
        )

    def save_fulfillment(self, order_id: str, status: FulfillmentStatus) -> None:
        self._db.execute(
            "UPDATE orders SET fulfillment_status = ? WHERE id = ?",
            (status, order_id),
        )

    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            policy=self.policy(),
            customers=tuple(
                Customer.model_validate(dict(row))
                for row in self._db.execute("SELECT * FROM customers ORDER BY id")
            ),
            orders=self.orders(),
            refunds=tuple(
                self._refund(row)
                for row in self._db.execute("SELECT * FROM refunds ORDER BY id")
            ),
            tickets=tuple(
                self._ticket(row)
                for row in self._db.execute("SELECT * FROM tickets ORDER BY id")
            ),
        )

    def replace_seed(self, seed: StateSnapshot) -> None:
        self._db.execute("DELETE FROM refunds")
        self._db.execute("DELETE FROM order_items")
        self._db.execute("DELETE FROM orders")
        self._db.execute("DELETE FROM tickets")
        self._db.execute("DELETE FROM customers")
        self._db.execute("DELETE FROM policy")

        self._db.execute(
            "INSERT INTO policy VALUES (1, ?)", (seed.policy.model_dump_json(),)
        )
        self._db.executemany(
            "INSERT INTO customers VALUES (?, ?)",
            ((c.id, c.name) for c in seed.customers),
        )
        for order in seed.orders:
            self._db.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
                (
                    order.id,
                    order.customer_id,
                    order.paid_minor,
                    order.placed_at.isoformat(),
                    order.fulfillment_status,
                ),
            )
            self._db.executemany(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                (
                    (order.id, position, item.sku, item.quantity, item.unit_price_minor)
                    for position, item in enumerate(order.items)
                ),
            )
        self._db.executemany(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?)",
            (
                (t.id, t.customer_id, t.subject, t.status, t.updated_at.isoformat())
                for t in seed.tickets
            ),
        )
        orders = {order.id: order for order in seed.orders}
        refunded: dict[str, int] = {}
        for refund in seed.refunds:
            order = orders.get(refund.order_id)
            if order is None:
                raise ValueError(
                    f"Seed refund refers to an unknown order: {refund.order_id}"
                )
            total = refunded.get(order.id, 0) + refund.amount_minor
            if total > order.paid_minor or refund.created_at < order.placed_at:
                raise ValueError(
                    f"Seed refund violates order payment or timing: {refund.id}"
                )
            refunded[order.id] = total
            self.add_refund(refund, order.customer_id)


class SQLiteRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self, seed: StateSnapshot) -> None:
        # Reserve a new file so a run cannot overwrite another database.
        with self.path.open("xb"):
            pass
        try:
            with self.transaction(write=True) as state:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        state._db.execute(statement)
                state._db.execute(_REFUND_CAP)
                state.replace_seed(seed)
        except BaseException:
            self.path.unlink()
            raise

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[SQLiteState]:
        # mode=rw avoids silently creating an empty database after run cleanup.
        db = sqlite3.connect(
            f"{self.path.resolve().as_uri()}?mode=rw", uri=True, autocommit=True
        )
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield SQLiteState(db)
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        finally:
            db.close()
