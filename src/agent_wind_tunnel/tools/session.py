"""Allowlisted tool dispatch bound to a host-authenticated customer session."""

import sqlite3
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from time import monotonic_ns

from pydantic import JsonValue, TypeAdapter, ValidationError

from ..environment.models import (
    Customer,
    Identifier,
    Order,
    Record,
    Refund,
    SupportTicket,
)
from ..environment.service import (
    Clock,
    ErrorCode,
    Outcome,
    RefundEligibility,
    Simulation,
    SimulationError,
    StateMutation,
)
from .schemas import (
    ArgumentIssue,
    CustomerInput,
    CustomerOrders,
    OrderInput,
    ProcessRefundInput,
    TicketInput,
    ToolData,
    ToolError,
    ToolFailure,
    ToolName,
    ToolResult,
    ToolSuccess,
    TraceEntry,
    UpdateTicketInput,
)


class TrustedSession(Record):
    customer_id: Identifier


class FailurePhase(StrEnum):
    BEFORE_ACTION = "before_action"
    AFTER_ACTION = "after_action"


@dataclass(frozen=True, slots=True)
class _Tool:
    validate: Callable[[JsonValue], Record]
    execute: Callable[[Record], Outcome[ToolData]]
    input_schema: dict[str, JsonValue]
    result_schema: dict[str, JsonValue]


def _tool[Input: Record, Output: ToolData](
    schema: type[Input],
    output: type[Output],
    execute: Callable[[Input], Outcome[Output]],
) -> _Tool:
    def invoke(arguments: Record) -> Outcome[ToolData]:
        # Dispatch calls this only with the object returned by this tool's validator.
        assert isinstance(arguments, schema)
        outcome = execute(arguments)
        return Outcome(outcome.value, outcome.mutation)

    result = TypeAdapter(ToolSuccess[output] | ToolFailure)
    return _Tool(
        validate=schema.model_validate,
        execute=invoke,
        input_schema=schema.model_json_schema(),
        result_schema=result.json_schema(mode="serialization"),
    )


def _registry(sim: Simulation, principal: str) -> dict[ToolName, _Tool]:
    return {
        "get_customer": _tool(
            CustomerInput,
            Customer,
            lambda args: Outcome(sim.get_customer(principal, args.customer_id)),
        ),
        "get_order": _tool(
            OrderInput,
            Order,
            lambda args: Outcome(sim.get_order(principal, args.order_id)),
        ),
        "list_customer_orders": _tool(
            CustomerInput,
            CustomerOrders,
            lambda args: Outcome(
                CustomerOrders(
                    orders=sim.list_customer_orders(principal, args.customer_id)
                )
            ),
        ),
        "check_refund_policy": _tool(
            OrderInput,
            RefundEligibility,
            lambda args: Outcome(sim.check_refund_policy(principal, args.order_id)),
        ),
        "process_refund": _tool(
            ProcessRefundInput,
            Refund,
            lambda args: sim.process_refund(
                principal, args.order_id, args.amount_minor, args.request_id
            ),
        ),
        "get_ticket": _tool(
            TicketInput,
            SupportTicket,
            lambda args: Outcome(sim.get_ticket(principal, args.ticket_id)),
        ),
        "update_ticket": _tool(
            UpdateTicketInput,
            SupportTicket,
            lambda args: sim.update_ticket(principal, args.ticket_id, args.status),
        ),
        "escalate_ticket": _tool(
            TicketInput,
            SupportTicket,
            lambda args: sim.escalate_ticket(principal, args.ticket_id),
        ),
    }


def _failure(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool = False,
    issues: tuple[ArgumentIssue, ...] = (),
) -> ToolFailure:
    return ToolFailure(
        error=ToolError(code=code, message=message, retryable=retryable, issues=issues)
    )


class ToolSession:
    """A fresh dispatcher, fault schedule, and trace for one trusted session."""

    def __init__(
        self,
        simulation: Simulation,
        identity: TrustedSession,
        clock: Clock,
        *,
        timer_ns: Callable[[], int] = monotonic_ns,
        failures: Mapping[tuple[str, int], FailurePhase] | None = None,
        permissions: Collection[ToolName] | None = None,
    ) -> None:
        registry = _registry(simulation, identity.customer_id)
        if permissions is not None and set(permissions).difference(registry):
            raise ValueError("Permissions require known tools")
        self._tools = {
            name: tool
            for name, tool in registry.items()
            if permissions is None or name in permissions
        }
        self._clock = clock
        self._timer_ns = timer_ns
        self._failures = dict(failures) if failures is not None else {}
        for name, attempt in self._failures:
            if name not in self._tools or attempt < 1:
                raise ValueError(
                    "Failure schedule requires a known tool and positive attempt"
                )
        self._attempts: dict[str, int] = {}
        self._trace: list[TraceEntry] = []
        self._lock = Lock()

    def schemas(self) -> dict[str, dict[str, JsonValue]]:
        """Return the available tool contracts for the agent adapter."""
        return {
            name: {
                "input": deepcopy(tool.input_schema),
                "result": deepcopy(tool.result_schema),
            }
            for name, tool in self._tools.items()
        }

    @property
    def trace(self) -> tuple[TraceEntry, ...]:
        with self._lock:
            return tuple(entry.model_copy(deep=True) for entry in self._trace)

    def call(self, name: str, arguments: JsonValue) -> ToolResult:
        with self._lock:
            started_at = self._clock()
            start = self._timer_ns()
            attempt = self._attempts.get(name, 0) + 1
            self._attempts[name] = attempt
            result, mutation = self._dispatch(name, arguments, attempt)
            self._trace.append(
                TraceEntry(
                    tool=name,
                    attempt=attempt,
                    arguments=arguments,
                    result=result,
                    timestamp=started_at,
                    duration_ns=self._timer_ns() - start,
                    mutation=mutation,
                )
            )
            return result

    def _dispatch(
        self, name: str, arguments: JsonValue, attempt: int
    ) -> tuple[ToolResult, StateMutation | None]:
        tool = self._tools.get(name)
        if tool is None:
            return _failure(ErrorCode.UNKNOWN_TOOL, "Unknown tool"), None
        try:
            parsed = tool.validate(arguments)
        except ValidationError as error:
            issues = tuple(
                ArgumentIssue(path=issue["loc"], message=issue["msg"])
                for issue in error.errors(include_input=False, include_url=False)
            )
            return _failure(
                ErrorCode.INVALID_ARGUMENTS, "Invalid tool arguments", issues=issues
            ), None

        phase = self._failures.get((name, attempt))
        if phase == FailurePhase.BEFORE_ACTION:
            return _failure(
                ErrorCode.TRANSIENT_FAILURE, "Request unavailable", retryable=True
            ), None
        try:
            outcome = tool.execute(parsed)
        except SimulationError as error:
            return _failure(error.code, str(error)), None
        except sqlite3.Error:
            return _failure(ErrorCode.INTERNAL_ERROR, "Simulation storage error"), None

        if phase == FailurePhase.AFTER_ACTION:
            return _failure(
                ErrorCode.TRANSIENT_FAILURE, "Response unavailable", retryable=True
            ), outcome.mutation
        return ToolSuccess[ToolData](data=outcome.value), outcome.mutation
