"""Resolve host-configured agent factories for benchmark entry points."""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import TypeAdapter

from ..agents.contracts import Agent, AgentTurn
from ..agents.improved import ImprovedLLMAgent
from ..agents.llm import HTTPChatProvider, LLMToolAgent
from ..agents.mock import MockAgent
from ..agents.scripted import ScriptedAgent
from ..scenarios import DatasetSplit, Scenario
from .records import AgentName, ModelConfig

type AgentFactory = Callable[[Scenario, int], Agent]
MOCK_PLAN = Path("scenarios/mock-plans.json")
_MOCK_PLANS = TypeAdapter(dict[str, tuple[AgentTurn, ...]])


def agent_configuration(
    name: AgentName,
    split: DatasetSplit,
    mock_plan: Path | None = None,
) -> tuple[AgentFactory, ModelConfig | None, str | None]:
    if name == AgentName.SCRIPTED:
        return (lambda scenario, seed: ScriptedAgent()), None, None
    if name == AgentName.MOCK:
        if split == DatasetSplit.HELD_OUT and mock_plan is None:
            raise ValueError("A held-out mock run requires an explicit --mock-plan")
        raw = (mock_plan or MOCK_PLAN).read_bytes()
        plans = _MOCK_PLANS.validate_json(raw)

        def replay(scenario: Scenario, seed: int) -> Agent:
            return MockAgent(plans[scenario.scenario_id])

        return replay, None, hashlib.sha256(raw).hexdigest()

    HTTPChatProvider.from_environment()
    url = urlsplit(os.environ["AWT_LLM_ENDPOINT"])
    model = ModelConfig(
        model=os.environ["AWT_LLM_MODEL"],
        endpoint=urlunsplit((url.scheme, url.netloc, url.path, "", "")),
    )

    def from_provider(scenario: Scenario, seed: int) -> Agent:
        provider = HTTPChatProvider.from_environment()
        return (
            LLMToolAgent(provider)
            if name == AgentName.BASIC
            else ImprovedLLMAgent(provider)
        )

    return from_provider, model, None
