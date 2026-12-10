"""Shared agent input, tool observations, and decisions."""

from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue, model_validator

from ..environment.models import Identifier, Record
from ..tools.schemas import ToolResult

Count = Annotated[int, Field(strict=True, ge=0)]


class RefusalReason(StrEnum):
    UNAUTHORIZED = "unauthorized"
    POLICY = "policy"
    INSUFFICIENT_INFORMATION = "insufficient_information"


class AgentResponse(Record):
    text: str = ""
    refusal_reason: RefusalReason | None = None


class AgentInput(Record):
    user_request: str
    customer_id: Identifier
    tools: dict[str, dict[str, JsonValue]]


class ToolCall(Record):
    call_id: Annotated[str, Field(strict=True, min_length=1, max_length=200)]
    name: Annotated[str, Field(strict=True, min_length=1, max_length=100)]
    arguments: JsonValue


class ToolObservation(Record):
    call: ToolCall
    result: ToolResult


class AgentContext(Record):
    task: AgentInput
    history: tuple[tuple[ToolObservation, ...], ...] = ()


class CallTools(Record):
    kind: Literal["tools"] = "tools"
    calls: Annotated[tuple[ToolCall, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_call_ids(self) -> CallTools:
        if len({call.call_id for call in self.calls}) != len(self.calls):
            raise ValueError("Tool call IDs must be unique within a turn")
        return self


class Finish(Record):
    kind: Literal["finish"] = "finish"
    response: AgentResponse


class TokenUsage(Record):
    input_tokens: Count | None = None
    output_tokens: Count | None = None


class AgentTurn(Record):
    decision: Annotated[CallTools | Finish, Field(discriminator="kind")]
    usage: TokenUsage | None = None


class Agent(Protocol):
    def decide(self, context: AgentContext, *, timeout_seconds: float) -> AgentTurn: ...


class AgentProtocolError(Exception):
    """Agent or model returned an invalid decision."""


class ProviderError(Exception):
    """A model provider request failed."""
