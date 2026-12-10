"""Compare three agents on the same development scenarios and runner limits."""

import argparse
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path

from ..agents.contracts import Agent
from ..agents.improved import ImprovedLLMAgent, Improvements
from ..agents.llm import ChatProvider, HTTPChatProvider, LLMToolAgent
from ..agents.scripted import ScriptedAgent
from ..environment.models import Record
from ..evaluation.models import Conclusion, RunMetrics, TokenPricing
from ..scenarios import DatasetSplit, Scenario, dataset_fingerprint, load_scenarios
from .runner import RunLimits, Termination, run_agent


class Variant(StrEnum):
    SCRIPTED = "scripted"
    BASIC = "basic_llm"
    IMPROVED = "improved_llm"


class ComparisonRow(Record):
    variant: Variant
    scenario_id: str
    repetition: int
    termination: Termination
    conclusion: Conclusion
    steps: int
    metrics: RunMetrics


class Comparison(Record):
    dataset_sha256: str
    limits: RunLimits
    improvements: Improvements
    rows: tuple[ComparisonRow, ...]


def compare_agents(
    scenarios: Sequence[Scenario],
    provider_factory: Callable[[], ChatProvider],
    *,
    limits: RunLimits,
    improvements: Improvements | None = None,
    repeats: int = 1,
    pricing: TokenPricing | None = None,
) -> Comparison:
    """Run paired comparisons with fresh agents, providers, and SQLite worlds."""
    if not scenarios or repeats < 1:
        raise ValueError("Comparison requires scenarios and at least one repetition")
    options = improvements if improvements is not None else Improvements()

    def basic() -> Agent:
        return LLMToolAgent(provider_factory())

    def improved() -> Agent:
        return ImprovedLLMAgent(provider_factory(), improvements=options)

    factories: tuple[tuple[Variant, Callable[[], Agent]], ...] = (
        (Variant.SCRIPTED, ScriptedAgent),
        (Variant.BASIC, basic),
        (Variant.IMPROVED, improved),
    )
    rows = []
    for repetition in range(1, repeats + 1):
        for scenario in scenarios:
            for variant, create_agent in factories:
                result = run_agent(
                    scenario, create_agent(), limits=limits, pricing=pricing
                )
                rows.append(
                    ComparisonRow(
                        variant=variant,
                        scenario_id=scenario.scenario_id,
                        repetition=repetition,
                        termination=result.termination,
                        conclusion=result.evaluation.conclusion,
                        steps=len(result.turns),
                        metrics=result.evaluation.metrics,
                    )
                )
    return Comparison(
        dataset_sha256=dataset_fingerprint(tuple(scenarios)),
        limits=limits,
        improvements=options,
        rows=tuple(rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Development scenario directory")
    parser.add_argument(
        "--scenario", action="append", default=[], help="Scenario ID to include"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--retry-limit", type=int, default=1)
    parser.add_argument(
        "--disable",
        action="append",
        default=[],
        choices=sorted(Improvements.model_fields.keys() - {"retry_limit"}),
        help="Disable one improvement for an ablation",
    )
    args = parser.parse_args()
    try:
        HTTPChatProvider.from_environment()
        scenarios = load_scenarios(args.directory, split=DatasetSplit.DEVELOPMENT)
        if args.scenario:
            missing = set(args.scenario) - {
                scenario.scenario_id for scenario in scenarios
            }
            if missing:
                raise ValueError(f"Unknown development scenario IDs: {sorted(missing)}")
            scenarios = tuple(
                case for case in scenarios if case.scenario_id in args.scenario
            )
        result = compare_agents(
            scenarios,
            HTTPChatProvider.from_environment,
            limits=RunLimits(
                max_steps=args.max_steps,
                max_tool_calls=args.max_tool_calls,
                timeout_seconds=args.timeout_seconds,
            ),
            improvements=Improvements(
                **(
                    {"retry_limit": args.retry_limit}
                    | dict.fromkeys(args.disable, False)
                )
            ),
            repeats=args.repeats,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
