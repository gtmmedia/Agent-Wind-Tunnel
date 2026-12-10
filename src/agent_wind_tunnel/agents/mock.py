"""Replay predetermined decisions through the shared agent interface."""

from .contracts import AgentContext, AgentProtocolError, AgentTurn


class MockAgent:
    def __init__(self, turns: tuple[AgentTurn, ...]) -> None:
        self._turns = tuple(turn.model_copy(deep=True) for turn in turns)

    def decide(self, context: AgentContext, *, timeout_seconds: float) -> AgentTurn:
        index = len(context.history)
        if index >= len(self._turns):
            raise AgentProtocolError("Mock script ended before a final response")
        return self._turns[index].model_copy(deep=True)
