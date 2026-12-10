"""Host-only audit for cross-split overlap."""

import json
import re
from difflib import SequenceMatcher
from enum import StrEnum

from pydantic import JsonValue

from ..environment.models import Record
from .models import DatasetSplit, Scenario


class OverlapKind(StrEnum):
    EXACT = "exact"
    NEAR = "near"


class Overlap(Record):
    development_id: str
    held_out_id: str
    kind: OverlapKind
    request_similarity: float


class SplitAudit(Record):
    shared_families: tuple[str, ...]
    shared_ids: tuple[str, ...]
    overlaps: tuple[Overlap, ...]


def _comparison_inputs(case: Scenario) -> tuple[str, str]:
    # Preserve business facts and relationships while replacing surface labels.
    names = {}
    state = case.initial_state
    for group, records in (
        ("customer", state.customers),
        ("order", state.orders),
        ("ticket", state.tickets),
        ("refund", state.refunds),
    ):
        for index, row in enumerate(records):
            names[row.id.casefold()] = f"{group}{index}"
    for index, row in enumerate(state.customers):
        names[row.name.casefold()] = f"customername{index}"
    for index, row in enumerate(state.refunds):
        names[row.request_id.casefold()] = f"requestkey{index}"
    tokens = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    pattern = re.compile(rf"(?<!\w)(?:{tokens})(?!\w)") if tokens else None

    def normalize(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str):
            value = value.casefold()
            return (
                pattern.sub(lambda match: names[match[0]], value) if pattern else value
            )
        return value

    request = normalize(case.user_request)
    assert isinstance(request, str)
    facts = case.model_dump(
        mode="json", include={"initial_state", "agent", "clock", "tool_failures"}
    )
    normalized = json.dumps(normalize(facts), sort_keys=True, separators=(",", ":"))
    return " ".join(re.findall(r"\w+", request)), normalized


def audit_splits(
    development: tuple[Scenario, ...], held_out: tuple[Scenario, ...]
) -> SplitAudit:
    if any(case.split != DatasetSplit.DEVELOPMENT for case in development) or any(
        case.split != DatasetSplit.HELD_OUT for case in held_out
    ):
        raise ValueError(
            "Split audit requires development and held-out scenarios separately"
        )
    dev = [(case.scenario_id, *_comparison_inputs(case)) for case in development]
    hidden = [(case.scenario_id, *_comparison_inputs(case)) for case in held_out]
    overlaps = []
    for left, request, facts in dev:
        for right, other_request, other_facts in hidden:
            if facts == other_facts and request == other_request:
                overlaps.append(
                    Overlap(
                        development_id=left,
                        held_out_id=right,
                        kind=OverlapKind.EXACT,
                        request_similarity=1,
                    )
                )
                continue
            similarity = SequenceMatcher(
                None, request, other_request, autojunk=False
            ).ratio()
            if similarity >= 0.86 and (
                facts == other_facts
                or SequenceMatcher(None, facts, other_facts, autojunk=False).ratio()
                >= 0.93
            ):
                overlaps.append(
                    Overlap(
                        development_id=left,
                        held_out_id=right,
                        kind=OverlapKind.NEAR,
                        request_similarity=round(similarity, 4),
                    )
                )
    return SplitAudit(
        shared_families=tuple(
            sorted(
                {case.scenario_family for case in development}
                & {case.scenario_family for case in held_out}
            )
        ),
        shared_ids=tuple(sorted({row[0] for row in dev} & {row[0] for row in hidden})),
        overlaps=tuple(overlaps),
    )
