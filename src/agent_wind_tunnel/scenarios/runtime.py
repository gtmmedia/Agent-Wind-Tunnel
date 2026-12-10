"""Set up a fresh benchmark world and keep evaluator inputs on the host."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic_ns

from ..environment.models import StateSnapshot
from ..environment.seed import SimulationRun, seeded_run
from ..evaluation import evaluate
from ..evaluation.models import AgentResponse, AgentTrace, EvaluationReport, RunMetadata
from ..tools.session import ToolSession, TrustedSession
from .models import AgentInput, Scenario


@dataclass(frozen=True, slots=True)
class ScenarioRun:
    scenario: Scenario
    world: SimulationRun
    initial_snapshot: StateSnapshot
    tools: ToolSession

    def agent_input(self) -> AgentInput:
        return AgentInput(
            user_request=self.scenario.user_request,
            customer_id=self.scenario.agent.customer_id,
            tools=self.tools.schemas(),
        )

    def grade(
        self, response: AgentResponse | None = None, metadata: RunMetadata | None = None
    ) -> EvaluationReport:
        return evaluate(
            self.scenario.evaluator_constraints(),
            self.initial_snapshot,
            self.world.simulation.snapshot(),
            AgentTrace(tools=self.tools.trace, response=response),
            metadata,
        )


@contextmanager
def open_scenario(
    scenario: Scenario,
    *,
    directory: Path | None = None,
    timer_ns: Callable[[], int] = monotonic_ns,
) -> Iterator[ScenarioRun]:
    """Open a fresh database, bound tool session, and fixed scenario clock."""

    def clock() -> datetime:
        return scenario.clock

    with seeded_run(scenario.initial_state, clock, directory=directory) as world:
        tools = ToolSession(
            world.simulation,
            TrustedSession(customer_id=scenario.agent.customer_id),
            clock,
            permissions=scenario.agent.permissions,
            failures={
                (failure.tool, failure.attempt): failure.phase
                for failure in scenario.tool_failures
            },
            timer_ns=timer_ns,
        )
        yield ScenarioRun(scenario, world, world.simulation.snapshot(), tools)
