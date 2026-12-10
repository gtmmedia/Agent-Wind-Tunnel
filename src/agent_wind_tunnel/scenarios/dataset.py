"""Load, validate, and fingerprint one scenario split."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from pydantic import JsonValue

from ..environment.seed import seeded_run
from .models import DatasetSplit, Scenario

_FACTS = {"user_request", "initial_state", "agent", "clock", "tool_failures"}


def _canonical(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _scalar_change(
    left: JsonValue, right: JsonValue, path: str = ""
) -> list[str | None]:
    if (
        isinstance(left, dict)
        and isinstance(right, dict)
        and left.keys() == right.keys()
    ):
        return [
            change
            for key in sorted(left)
            for change in _scalar_change(left[key], right[key], f"{path}/{key}")
        ]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [
            change
            for index, (old, new) in enumerate(zip(left, right, strict=True))
            for change in _scalar_change(old, new, f"{path}/{index}")
        ]
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return [None]
    return [] if type(left) is type(right) and left == right else [path]


def _validate_pairs(scenarios: tuple[Scenario, ...]) -> None:
    grouped: dict[str, list[Scenario]] = defaultdict(list)
    for scenario in scenarios:
        if scenario.counterfactual is not None:
            grouped[scenario.counterfactual.pair_id].append(scenario)

    for pair_id, members in grouped.items():
        if len(members) != 2:
            raise ValueError(
                f"Counterfactual pair {pair_id} requires exactly two members"
            )
        left, right = members
        assert left.counterfactual is not None and right.counterfactual is not None
        path = left.counterfactual.fact_path
        if (
            right.counterfactual.fact_path != path
            or left.scenario_family != right.scenario_family
            or left.difficulty != right.difficulty
        ):
            raise ValueError(
                f"Counterfactual pair {pair_id} must share metadata and fact path"
            )
        changes = _scalar_change(
            left.model_dump(mode="json", include=_FACTS),
            right.model_dump(mode="json", include=_FACTS),
        )
        if changes != [path]:
            raise ValueError(
                f"Counterfactual pair {pair_id} must change only {path}; got {changes}"
            )
        left_answers, right_answers = (
            {
                _canonical(outcome.model_dump(mode="json", exclude={"name"}))
                for outcome in member.expected.outcomes
            }
            for member in members
        )
        if left_answers == right_answers:
            raise ValueError(
                f"Counterfactual pair {pair_id} must change the expected action"
            )


def _validate_paraphrases(scenarios: tuple[Scenario, ...]) -> None:
    groups: dict[str, list[Scenario]] = defaultdict(list)
    for scenario in scenarios:
        if scenario.paraphrase_group is not None:
            groups[scenario.paraphrase_group].append(scenario)
    ignored = {"scenario_id", "user_request", "counterfactual"}
    for name, members in groups.items():
        requests = {item.user_request.casefold() for item in members}
        if len(requests) != len(members) or len(members) < 2:
            raise ValueError(f"Paraphrase group {name} needs distinct requests")
        reference = members[0].model_dump(exclude=ignored)
        if any(item.model_dump(exclude=ignored) != reference for item in members[1:]):
            raise ValueError(
                f"Paraphrase group {name} must preserve setup and outcomes"
            )


def load_scenarios(directory: Path, *, split: DatasetSplit) -> tuple[Scenario, ...]:
    """Load one explicit split from JSON files directly in the selected directory."""
    scenarios = []
    seen = set()
    for path in sorted(directory.glob("*.json")):
        try:
            scenario = Scenario.model_validate_json(path.read_text(encoding="utf-8"))
            if scenario.split != split:
                raise ValueError(f"Expected split {split}, got {scenario.split}")
            if scenario.scenario_id in seen:
                raise ValueError(f"Duplicate scenario ID {scenario.scenario_id}")
            with seeded_run(scenario.initial_state, lambda: scenario.clock):
                pass  # Validate references, uniqueness, and seeded balances in SQLite.
        except (ValueError, sqlite3.IntegrityError) as error:
            raise ValueError(f"{path.name}: {error}") from error
        seen.add(scenario.scenario_id)
        scenarios.append(scenario)
    if not scenarios:
        raise ValueError(f"No JSON scenarios found in {directory}")
    ordered = tuple(sorted(scenarios, key=lambda item: item.scenario_id))
    _validate_pairs(ordered)
    _validate_paraphrases(ordered)
    return ordered


def dataset_fingerprint(scenarios: tuple[Scenario, ...]) -> str:
    """Hash normalized scenario contents in scenario ID order."""
    contents = [
        scenario.model_dump(
            mode="json",
            exclude={"paraphrase_group"} if scenario.paraphrase_group is None else None,
        )
        for scenario in sorted(scenarios, key=lambda item: item.scenario_id)
    ]
    return hashlib.sha256(_canonical(contents).encode("utf-8")).hexdigest()
