# Local simulation and tools

AgentWindTunnel runs this simulation in a temporary SQLite database. Each call to `seeded_run` creates a fresh database from a validated `StateSnapshot` and cleans it up on context exit. The host can take before and after snapshots. `run.reset()` restores the seed in one transaction. Use a fresh tool session to reset the trace and failure counters, and reset any mutable clock in the host.

With the local virtual environment installed as described in the repository README, run this example in Python 3.14.

```python
from agent_wind_tunnel.environment.seed import DEMO_TIME, demo_seed, seeded_run
from agent_wind_tunnel.tools.session import ToolSession, TrustedSession


def clock():
    return DEMO_TIME


with seeded_run(demo_seed(), clock) as run:
    before = run.simulation.snapshot()
    tools = ToolSession(run.simulation, TrustedSession(customer_id="cust-1"), clock)
    result = tools.call(
        "process_refund",
        {"order_id": "order-1", "amount_minor": 500, "request_id": "refund-1"},
    )
    print(result.model_dump_json())
    print(tools.trace[-1].model_dump_json())
    assert len(run.simulation.snapshot().refunds) == len(before.refunds) + 1
    assert run.reset() == before
```

## Business rules

- Order fulfillment progresses from pending to shipped to delivered. Only pending orders can be canceled. Fulfillment changes are host operations.
- Open tickets can be escalated or resolved. Escalated tickets can be resolved. Resolved tickets can be reopened or closed. Closed tickets are terminal. Use `escalate_ticket` to escalate.
- Refund amounts are positive integers in minor units, for example 500 cents. A scenario uses one denomination. A scenario policy can configure eligible fulfillment statuses, the inclusive window from order placement, and a cumulative per-order cap. The default allows delivered and canceled orders within 30 days. The total can never exceed the original payment.
- `process_refund` checks policy and balance in the SQLite write transaction. Repeating a request ID with the same order and amount replays the refund. Reusing it for another accessible order or a different amount returns an idempotency conflict. Request IDs are scoped to a customer. Distinct request IDs can represent separate partial refunds.

## Tool boundary

The host creates `TrustedSession` from authenticated or benchmark-assigned identity. An agent adapter exposes the tool names and JSON schemas from `ToolSession.schemas()` and forwards decoded JSON arguments to `ToolSession.call()`. Every input is validated. A customer or record ID in an argument identifies the requested object. The simulation derives permission from the bound session. Missing and inaccessible records share the same error to avoid exposing their existence.

A system prompt guides the agent's choices. The host and tool implementation enforce access even when the model issues an unexpected call. Keep the session constructor, repositories, seed, snapshots, and trace behind the adapter. The adapter can expose only the eight business tools.

The host can inject failures keyed by tool name and one-based call attempt. `BEFORE_ACTION` returns a retryable error before execution. `AFTER_ACTION` returns a retryable error after a successful action, so its trace records any committed mutation. Reuse the request ID when retrying a refund. Fetch the ticket to confirm its status after a lost ticket response. The host can supply a fixed wall clock and deterministic monotonic nanosecond timer to reproduce trace times and durations.
