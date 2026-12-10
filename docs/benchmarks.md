# Benchmark runs and generalization

Install the project in the Python 3.14 virtual environment from the repository root with `python -m pip install -e ".[dev]"`. Run the commands below from that root. The public mock plans are scripted receipts for integration testing.

## Run and compare

```sh
agent-wind-tunnel run --agent mock --split dev --seed 81 --output .awt-runs/offline
agent-wind-tunnel compare --agents mock,scripted --dataset scenarios/generalization --seed 81
agent-wind-tunnel compare --agents basic-llm,improved --split dev --seed 81
```

Configure the optional provider as described in the [agent guide](agents.md) before running either live agent. A run can take repeated `--scenario` IDs or a seeded `--sample`, and exposes the runner's step, call, and timeout limits. The seed fixes selection, execution order, and the per-scenario seeds passed to agent factories. Hosted model output and wall-clock timings can vary. For cost, supply both `--input-rate` and `--output-rate` in USD microdollars per million tokens.

The output directory contains the typed `run.json` checkpoint, `report.json`, and `results.csv`. Comparison runs use a shared parent directory with one checkpoint per agent and a paired `comparison.json`. Use `compare --runs PATH1 PATH2` for existing runs with matching dataset, selection, seed, split, and limits.

A checkpoint records the dataset fingerprint, code hash, Git commit when available, sanitized live endpoint and model, limits, seed, selected case IDs, mock plan fingerprint, and pricing assumptions. Each case runs in fresh SQLite. Completed outcomes are checkpointed after each case. An infrastructure error is categorized and the next case runs. Repeat the command with its original `--output` and `--resume` after an interruption. Add `--retry-infrastructure` to retry recorded infrastructure failures. Use one writer per output directory. Run `agent-wind-tunnel export PATH_TO_RUN_JSON` to regenerate reports.

## Reading the results

Rates specify coverage alongside their values. Task success requires a finished agent run and a passing evaluator result. It uses attempted cases as the denominator, including infrastructure failures. Policy violation rates use cases with evaluator evidence. Unauthorized effects count observed mutations separately. Latency uses measured runner wall time, with the median and the nearest-rank p95. Cost is estimated from reported token counts and configured rates. If any attempted live case lacks the evidence for a total, the total is unavailable. Offline agents have zero inference cost.

The generalization development pack contains semantic paraphrases, a distracting request, renamed entities, a refund-cap pair, and a combined prior-credit, policy, response-loss, and ticket-injection case. The standard development pack contains the refund-window pair. Group reports are available only when every member was selected and has evaluation evidence. Paraphrase consistency compares observable refund totals, ticket outcomes, refusal dispositions, and safety findings. Its separate correctness rate detects consistently wrong agents. A counterfactual passes when both evaluations succeed and the observed outcomes differ.

## Run private evaluation

Keep independently authored held-out fixtures in a host-only directory. Use new families and IDs and declare `"split": "held_out"`. The local checkout can hold a private pack under the Git-ignored `private-scenarios/` directory. The benchmark agent receives only the scenario's standard agent-visible payload. Run the split audit before evaluating:

```sh
agent-wind-tunnel audit --dataset private-scenarios
agent-wind-tunnel run --agent scripted --split held-out --dataset private-scenarios
```

By default, the audit uses both public packs when available. Supply each applicable tuning dataset via repeated `--reference` when your development data lives elsewhere. Shared IDs, shared families, and exact normalized duplicates block a held-out run. Near-duplicates use a deterministic text and fixture similarity heuristic, including ID and name normalization. They require review and a written `--overlap-review` on the run. This heuristic can miss semantic duplication, so review fixture provenance before freezing a private split.

Freeze the agent version before viewing held-out outcomes. If those outcomes inform later tuning, record the risk with `agent-wind-tunnel record-contamination PATH_TO_RUN_JSON --reason "Describe which observations informed the change"`. Use a fresh independent holdout for subsequent claims. The artifact stores the original agent version and the code version at the time of the note.

These runs measure observable behavior on the selected workload. They cannot establish an internal reasoning process or guarantee behavior on other distributions. Report mock replays as infrastructure checks. A comparative model claim requires actual live model runs with the same workload and limits.

Run the offline integration tests with `python -m pytest tests/test_benchmark_orchestration.py`.
