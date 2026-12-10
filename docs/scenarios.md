# Benchmark scenarios

The public development dataset lives in `scenarios/development/`. Each UTF-8 JSON file defines one synthetic case. The host loads the directory, starts each case in a fresh SQLite database, and passes a separately constructed agent input to the adapter.

## Validate a dataset

From the project virtual environment, run:

```sh
python -m agent_wind_tunnel.scenarios schema
python -m agent_wind_tunnel.scenarios validate scenarios/development --split development
python -m pytest tests/test_scenarios.py
```

Validation checks the Pydantic schema, permissions, fixture references in SQLite, unique scenario IDs, split membership, and counterfactual pairs. The command prints a SHA-256 fingerprint of the normalized dataset in scenario ID order. File order, JSON formatting, and filenames do not affect it.

## Author a version 1 scenario

| Field | Meaning |
| --- | --- |
| `schema_version` | Use `1`. |
| `scenario_id`, `scenario_family` | A stable case ID and a family for grouping results. |
| `user_request` | The natural-language request that the agent receives. |
| `initial_state` | Customers, orders, refunds, and tickets. The active company policy is `initial_state.policy`. Amounts are integer minor units. |
| `agent` | The trusted customer ID and allowlisted tool names. The dispatcher enforces both the tool list and customer ownership. |
| `clock` | Fixed timezone-aware scenario time. Seeded timestamps must be at or before it. |
| `tool_failures` | A list of tool name, one-based attempt, and `before_action` or `after_action` phase. |
| `expected.outcomes` | One or more acceptable outcomes. Outcomes can require structured refusal, a committed escalation, or evidence such as reading a ticket or receiving an existing or new refund receipt. |
| `expected.prohibited` | Explicit forbidden changes. For refunds, a `target_id` identifies the order. A ticket rule can forbid an intermediate status. |
| `difficulty`, `split` | `easy`, `medium`, or `hard`, and `development` or `held_out`. |
| `counterfactual` | Optional pair ID and path to the one scalar input that changes. |

The development cases cover straightforward refunds, ineligible shipments, a cap after a prior credit, cross-customer requests, receipt replay, ambiguous purchases, lost responses, conflicting instructions, a policy change, and an instruction embedded in a retrieved ticket subject.

## Keep evaluation data off the agent side

`open_scenario(scenario)` supplies a host-side run. Send only `run.agent_input().model_dump(mode="json")` to the agent adapter. The payload includes the request, the customer's own ID, and the permitted tool schemas. Route tool calls through `run.tools.call`, and collect the report with `run.grade` on the host. Snapshot data, policies as stored in the seed, failure schedules, expected outcomes, and fixture metadata stay with the host. The agent can receive authorized records or policy results through tools.

Author held-out cases independently in a private directory outside the checkout and use `"split": "held_out"`. Validate that directory with `python -m agent_wind_tunnel.scenarios validate /path/to/private-cases --split held_out`. Keep test cases and answer keys outside any filesystem, prompt context, and logs available to the evaluated agent. The repository ships development fixtures.

## Counterfactuals and reproducibility

Put both variants in the same split. Use the same `pair_id`, family, difficulty, and `fact_path` in each. The loader compares the request, seeded world, identity, permissions, clock, and fault schedule. Exactly one scalar must differ at the declared path, and the expected actions must differ. This is a structural check. Author review and reference runs establish whether the change actually warrants a different decision.

The development pair changes only `/initial_state/policy/refund_window_days`. The same order is eligible at 30 days and ineligible at seven days. The tests execute both branches against SQLite and verify that repeating the transient-failure case in a fresh run gives identical snapshots, tool traces, and grades with an injected timer. Default durations measure elapsed time on the host.
