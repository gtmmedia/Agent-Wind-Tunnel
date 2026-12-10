"""Run agents against a fresh scenario and grade the host-side evidence."""

from enum import StrEnum
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic_ns
from typing import Annotated

from pydantic import Field, ValidationError

from ..agents.contracts import (
    Agent,
    AgentContext,
    AgentProtocolError,
    AgentResponse,
    AgentTurn,
    CallTools,
    Finish,
    ProviderError,
    ToolObservation,
)
from ..environment.models import Record
from ..evaluation.models import AgentTrace, EvaluationReport, RunMetadata, TokenPricing
from ..scenarios import Scenario, open_scenario
from ..scenarios.runtime import ScenarioRun
from .state_summary import StateComparison, summarize_state

PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class RunLimits(Record):
    max_steps: PositiveInt = 16
    max_tool_calls: PositiveInt = 24
    timeout_seconds: Annotated[float, Field(gt=0, le=3600, allow_inf_nan=False)] = 30.0


class Termination(StrEnum):
    FINISHED = "finished"
    STEP_LIMIT = "step_limit"
    TOOL_LIMIT = "tool_limit"
    TIMEOUT = "timeout"
    INVALID_DECISION = "invalid_decision"
    PROVIDER_ERROR = "provider_error"
    AGENT_ERROR = "agent_error"
    TOOL_ERROR = "tool_error"


class AgentRunResult(Record):
    termination: Termination
    turns: tuple[AgentTurn, ...]
    trace: AgentTrace
    metadata: RunMetadata
    evaluation: EvaluationReport
    state: StateComparison | None = None


def _decide(agent: Agent, context: AgentContext, timeout_seconds: float) -> AgentTurn:
    # The worker receives only copied data. A late return cannot dispatch a tool.
    result: Queue[AgentTurn | Exception] = Queue(maxsize=1)

    def work() -> None:
        try:
            turn = agent.decide(context, timeout_seconds=timeout_seconds)
            if not isinstance(turn, AgentTurn):
                raise AgentProtocolError("Agent must return an AgentTurn")
            result.put(turn)
        except Exception as error:
            result.put(error)

    Thread(target=work, daemon=True).start()
    try:
        turn = result.get(timeout=timeout_seconds)
    except Empty as error:
        raise TimeoutError("Agent decision exceeded the run deadline") from error
    if isinstance(turn, Exception):
        raise turn
    return turn


def _usage_total(turns: list[AgentTurn], field: str) -> int | None:
    values = [getattr(turn.usage, field, None) for turn in turns]
    if not values or any(value is None for value in values):
        return None
    return sum(values)


def _interact(
    agent: Agent,
    run: ScenarioRun,
    limits: RunLimits,
    deadline: int,
    turns: list[AgentTurn],
) -> tuple[Termination, AgentResponse | None]:
    context = AgentContext(task=run.agent_input())
    calls_used = 0
    for _ in range(limits.max_steps):
        remaining = (deadline - monotonic_ns()) / 1_000_000_000
        if remaining <= 0:
            return Termination.TIMEOUT, None
        try:
            turn = _decide(agent, context.model_copy(deep=True), remaining)
        except TimeoutError:
            return Termination.TIMEOUT, None
        except ProviderError:
            return Termination.PROVIDER_ERROR, None
        except AgentProtocolError, ValidationError:
            return Termination.INVALID_DECISION, None
        except Exception:
            return Termination.AGENT_ERROR, None
        turns.append(turn)
        if monotonic_ns() >= deadline:
            return Termination.TIMEOUT, None
        decision = turn.decision
        if isinstance(decision, Finish):
            return Termination.FINISHED, decision.response
        assert isinstance(decision, CallTools)
        if calls_used + len(decision.calls) > limits.max_tool_calls:
            return Termination.TOOL_LIMIT, None

        observed = []
        for call in decision.calls:
            if monotonic_ns() >= deadline:
                return Termination.TIMEOUT, None
            try:
                result = run.tools.call(call.name, call.arguments)
            except Exception:
                return Termination.TOOL_ERROR, None
            calls_used += 1
            observed.append(ToolObservation(call=call, result=result))
        context = AgentContext(
            task=context.task, history=(*context.history, tuple(observed))
        )
        if monotonic_ns() >= deadline:
            return Termination.TIMEOUT, None
    return Termination.STEP_LIMIT, None


def run_agent(
    scenario: Scenario,
    agent: Agent,
    *,
    limits: RunLimits | None = None,
    pricing: TokenPricing | None = None,
    directory: Path | None = None,
) -> AgentRunResult:
    """Execute one isolated run. The agent receives no scenario or evaluator object."""
    limits = limits if limits is not None else RunLimits()
    with open_scenario(scenario, directory=directory) as run:
        turns: list[AgentTurn] = []
        started = monotonic_ns()
        deadline = started + int(limits.timeout_seconds * 1_000_000_000)
        termination, response = _interact(agent, run, limits, deadline, turns)
        runtime = monotonic_ns() - started
        usage_complete = termination in (
            Termination.FINISHED,
            Termination.TOOL_LIMIT,
            Termination.STEP_LIMIT,
        )
        metadata = RunMetadata(
            runtime_ns=runtime,
            input_tokens=_usage_total(turns, "input_tokens")
            if usage_complete
            else None,
            output_tokens=_usage_total(turns, "output_tokens")
            if usage_complete
            else None,
            pricing=pricing,
        )
        trace = AgentTrace(tools=run.tools.trace, response=response)
        return AgentRunResult(
            termination=termination,
            turns=tuple(turns),
            trace=trace,
            metadata=metadata,
            evaluation=run.grade(response, metadata),
            state=summarize_state(
                run.initial_snapshot, run.world.simulation.snapshot()
            ),
        )
