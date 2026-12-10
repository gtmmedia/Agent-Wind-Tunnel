# Running agents

All three agents use the same runner. The runner opens a fresh scenario database and binds the scenario's customer identity and tool permissions. Agent decisions contain a batch of tool requests or a final response. Each agent receives the customer request, its own ID, the permitted tool schemas, and its own prior tool results.

See the [improved agent guide](improved-agent.md) for configurable tool-use checks, paired comparisons, and ablation commands.

The host keeps the seed, fault schedule, expected outcomes, evaluator, traces with mutation details, and evaluation reports. The supplied Python agents and provider adapters run as trusted application code. The live model sees only serialized task and tool messages. This runner provides no sandbox for arbitrary Python plugins.

## Run the deterministic baseline

From the configured project virtual environment:

```python
from pathlib import Path

from agent_wind_tunnel.agents.scripted import ScriptedAgent
from agent_wind_tunnel.benchmarking.runner import RunLimits, run_agent
from agent_wind_tunnel.scenarios import DatasetSplit, load_scenarios

scenarios = load_scenarios(
    Path("scenarios/development"), split=DatasetSplit.DEVELOPMENT
)
scenario = next(
    case for case in scenarios if case.scenario_id == "valid-canceled-order"
)

result = run_agent(scenario, ScriptedAgent(), limits=RunLimits(max_steps=10))
print(result.termination, result.evaluation.conclusion)
```

The scripted baseline handles direct refund requests, certain partial refund requests, owned-ticket escalation, and explicit request-ID replays. It uses simple request parsing and observable tool data. It asks for clarification when it cannot identify the target or amount. Use `MockAgent` with a tuple of `AgentTurn` records to replay explicit tool calls and final responses. The same mock instance starts from its first turn in each run.

## Optional live tool calling

Set `AWT_LLM_ENDPOINT` to the full Chat Completions URL, such as `https://api.openai.com/v1/chat/completions`, and `AWT_LLM_MODEL` to a model that supports function calling on that endpoint. Set `AWT_LLM_API_KEY` in the shell if the endpoint requires bearer authentication. A loopback endpoint can use HTTP for local development. The adapter uses the standard library. See the [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat) for the wire format.

With `scenario` selected as in the first example:

```python
from agent_wind_tunnel.agents.llm import HTTPChatProvider, LLMToolAgent

provider = HTTPChatProvider.from_environment()
result = run_agent(scenario, LLMToolAgent(provider))
print(result.termination, result.evaluation.conclusion)
```

A provider can also implement `ChatProvider.complete` directly. The offline suite injects a fake provider and exercises the same tool-call parsing, dispatch, feedback, and grading loop without sending a network request.

## Limits and evidence

- The step budget counts decisions, including the final response. A separate tool-call budget rejects a batch that exceeds the remaining allowance before dispatching it.
- A wall-clock deadline bounds decision waits and prevents new calls after expiry. An in-flight local tool completes its transaction, and its trace records any committed effect. A late model reply cannot dispatch tools.
- The result separates the runner's termination reason from the evaluator's business conclusion. Even an interrupted run can leave an observable committed action.
- Token counts are retained per decision when reported. Run totals and estimated cost require complete counts. To estimate cost, pass explicit `TokenPricing` to the runner.
