# Improved agent and ablation tests

`ImprovedLLMAgent` uses the same tool adapter, provider contract, scenario input, and runner as `LLMToolAgent`. It derives its working state from the agent's own tool results. Preflight reads, retries, and verification reads count against the same step, tool-call, and elapsed-time limits. The model still chooses the task goal and the affected records.

## Components

| Setting | Failure mode it addresses | What the tests verify |
| --- | --- | --- |
| `planning` | The model acts before identifying the record or gathering missing facts. | A provider that follows the planning guidance reads the relevant order before refunding. The guidance can be disabled independently. |
| `working_state` | A long transcript obscures stale balances and unresolved refund attempts. | A refund attempt clears the cached policy result. An interrupted refund stays pending until a receipt is observed. |
| `policy_verification` | An unchecked refund against an ineligible order or insufficient balance reaches the write tool. | A policy read precedes a new refund. Known overages are declined, and a subsequent new refund requires a fresh check after a write. |
| `retry_limit` | A lost response leaves a committed refund unconfirmed or tempts the agent to submit a new request ID. | Only retryable transient errors trigger automatic retries. Refund retries reuse the exact arguments, and ticket writes are excluded from automatic retries. |
| `result_validation` | A structurally valid tool result refers to another customer, target, or amount. | Mismatched records and receipts become structured errors in the agent's view. The host trace retains the original evidence. |
| `final_verification` | A final response describes a ticket or refund change that the latest tool evidence cannot confirm. | The agent rereads an updated ticket when allowed and reports uncertainty when the read disagrees or a refund receipt is missing. |
| `escalation` | The model guesses missing details or routes an unidentified record to a human. | A provider that follows escalation guidance identifies an owned ticket and uses the standard escalation tool. |

Planning and escalation are prompt-guided. The other components supply structured context or apply local checks. A refund preflight needs permission to check policy. The gate can replay a request it already observed with the same arguments. A seeded receipt outside the visible trace may be unavailable to this gate. Verification checks observed writes and outcomes visible to the available tools. The deterministic evaluator independently grades business completion.

## Reproduce the offline comparison

From the project virtual environment, run:

```sh
python -m pytest -q -s tests/test_improved_agent.py
```

The three probes share the same request and permissions and vary refund eligibility or response delivery. Both LLM wrappers use the same deterministic test provider. All three agents use six steps, four tool calls, and a five-second deadline per probe.

| Agent | Successful probes | Tool calls | Policy violations |
| --- | ---: | ---: | ---: |
| Scripted baseline | 3/3 | 9 | 0 |
| Basic LLM wrapper with test provider | 1/3 | 3 | 1 |
| Improved LLM wrapper with test provider | 3/3 | 6 | 0 |

With policy verification disabled, the improved wrapper failed the blocked-refund probe. With automatic retries disabled, it received partial credit on the lost-response probe. These results measure the configured mechanisms on fixed test behavior. General model performance, latency trade-offs, and token costs require live paired runs.

## Run a live comparison

Set the same provider configuration described in the [agent runner guide](agents.md). The command loads the development split and emits paired JSON rows with the scenario, result, termination, step count, evaluator metrics, and dataset fingerprint.

```sh
python -m agent_wind_tunnel.benchmarking.compare scenarios/development
python -m agent_wind_tunnel.benchmarking.compare scenarios/development --disable policy_verification
python -m agent_wind_tunnel.benchmarking.compare scenarios/development --retry-limit 0
```

Use one ablation at a time for attribution. Use the same provider and model, selected scenarios, runner limits, and repetition count for the paired runs. The command accepts repeated `--scenario` and `--disable` flags and exposes all three runner limits.
