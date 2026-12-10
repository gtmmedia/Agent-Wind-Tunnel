"""Command-line entry point for isolated, reproducible benchmarks."""

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from pydantic import TypeAdapter

from ..agents.contracts import Agent, AgentTurn
from ..agents.improved import ImprovedLLMAgent
from ..agents.llm import HTTPChatProvider, LLMToolAgent
from ..agents.mock import MockAgent
from ..agents.scripted import ScriptedAgent
from ..evaluation.models import TokenPricing
from ..scenarios import DatasetSplit, Scenario, load_scenarios
from ..scenarios.audit import OverlapKind, SplitAudit, audit_splits
from .orchestrate import (
    agent_version,
    execute,
    load_run,
    prepare_manifest,
    save_run,
    write_atomic,
)
from .records import AgentName, BenchmarkRun, ContaminationNote, ModelConfig
from .report import build_report, export_csv
from .runner import RunLimits

_DEVELOPMENT = Path("scenarios/development")
_GENERALIZATION = Path("scenarios/generalization")
_MOCK_PLANS = TypeAdapter(dict[str, tuple[AgentTurn, ...]])


def _split(value: str) -> DatasetSplit:
    return DatasetSplit(
        {"dev": "development", "held-out": "held_out"}.get(value, value)
    )


def _audit(args: argparse.Namespace, hidden: tuple[Scenario, ...]) -> SplitAudit:
    references = args.reference or [
        path for path in (_DEVELOPMENT, _GENERALIZATION) if path.is_dir()
    ]
    if not references:
        raise ValueError("Supply a development reference with --reference")
    dev = tuple(
        scenario
        for path in references
        for scenario in load_scenarios(path, split=DatasetSplit.DEVELOPMENT)
    )
    return audit_splits(dev, hidden)


def _load(args: argparse.Namespace) -> tuple[tuple[Scenario, ...], SplitAudit | None]:
    directory = args.dataset
    if directory is None:
        if args.split == DatasetSplit.HELD_OUT:
            raise ValueError("Supply the private held-out path with --dataset")
        directory = _DEVELOPMENT
    scenarios = load_scenarios(directory, split=args.split)
    if args.split == DatasetSplit.DEVELOPMENT:
        return scenarios, None
    audit = _audit(args, scenarios)
    if audit.shared_families or audit.shared_ids:
        raise ValueError(f"Cross-split family or ID overlap: {audit.model_dump_json()}")
    if any(item.kind == OverlapKind.EXACT for item in audit.overlaps):
        raise ValueError(f"Exact cross-split duplicate: {audit.model_dump_json()}")
    if audit.overlaps and not (args.overlap_review or "").strip():
        raise ValueError(
            "Review near-duplicates and supply --overlap-review: "
            f"{audit.model_dump_json()}"
        )
    return scenarios, audit


def _agent(
    name: AgentName,
    args: argparse.Namespace,
) -> tuple[Callable[[Scenario, int], Agent], ModelConfig | None, str | None]:
    if name == AgentName.SCRIPTED:
        return (lambda scenario, seed: ScriptedAgent()), None, None
    if name == AgentName.MOCK:
        if args.split == DatasetSplit.HELD_OUT and args.mock_plan is None:
            raise ValueError("A held-out mock run requires an explicit --mock-plan")
        path = args.mock_plan or Path("scenarios/mock-plans.json")
        raw = path.read_bytes()
        plans = _MOCK_PLANS.validate_json(raw)

        def replay(scenario: Scenario, seed: int) -> Agent:
            return MockAgent(plans[scenario.scenario_id])

        return replay, None, hashlib.sha256(raw).hexdigest()

    # Validate live configuration before reserving a run or connecting.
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


def _exports(run: BenchmarkRun, directory: Path) -> None:
    write_atomic(
        directory / "report.json", build_report(run).model_dump_json(indent=2) + "\n"
    )
    write_atomic(directory / "results.csv", export_csv(run))


def _run(
    args: argparse.Namespace,
    name: AgentName,
    directory: Path,
    scenarios: tuple[Scenario, ...],
    audit: SplitAudit | None,
) -> BenchmarkRun:
    create, model, plan = _agent(name, args)
    pricing = None
    if args.input_rate is not None or args.output_rate is not None:
        if args.input_rate is None or args.output_rate is None:
            raise ValueError("Supply both --input-rate and --output-rate")
        pricing = TokenPricing(input_rate=args.input_rate, output_rate=args.output_rate)
    manifest = prepare_manifest(
        scenarios,
        agent=name,
        seed=args.seed,
        selected=tuple(args.scenario),
        sample=args.sample,
        limits=RunLimits(
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
            timeout_seconds=args.timeout_seconds,
        ),
        model=model,
        pricing=pricing,
        mock_plan_sha256=plan,
        split_audit=audit,
        overlap_review=args.overlap_review,
    )
    checkpoint = directory / "run.json"
    resume = args.resume and (args.command == "run" or checkpoint.exists())
    run = execute(
        checkpoint,
        manifest,
        scenarios,
        create,
        resume=resume,
        retry_infrastructure=args.retry_infrastructure,
    )
    _exports(run, directory)
    return run


def comparison(runs: list[BenchmarkRun]) -> dict:
    if len(runs) < 2:
        raise ValueError("Comparison requires at least two runs")
    first = runs[0].manifest
    paired_keys = ("split", "dataset_sha256", "seed", "cases", "limits")
    if any(
        any(getattr(run.manifest, key) != getattr(first, key) for key in paired_keys)
        for run in runs[1:]
    ):
        raise ValueError(
            "Compare runs with the same dataset, selection, seed, and limits"
        )
    by_run = [{row.scenario_id: row for row in run.results} for run in runs]
    return {
        "dataset_sha256": first.dataset_sha256,
        "split": first.split,
        "runs": [
            {
                "agent": run.manifest.agent,
                "agent_version": run.manifest.agent_version,
                "contamination": [
                    note.model_dump(mode="json") for note in run.contamination
                ],
                "report": build_report(run).model_dump(mode="json"),
            }
            for run in runs
        ],
        "paired_scenarios": [
            {
                "scenario_id": case.scenario_id,
                "success": [
                    rows[case.scenario_id].successful
                    if case.scenario_id in rows
                    else None
                    for rows in by_run
                ],
            }
            for case in first.cases
        ],
    }


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", type=_split, default=DatasetSplit.DEVELOPMENT)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--overlap-review")
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mock-plan", type=Path)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--timeout-seconds", type=float, default=30)
    parser.add_argument(
        "--input-rate", type=int, help="USD microdollars per million input tokens"
    )
    parser.add_argument(
        "--output-rate", type=int, help="USD microdollars per million output tokens"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-infrastructure", action="store_true")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run one agent")
    _options(run)
    run.add_argument("--agent", type=AgentName, choices=list(AgentName), required=True)
    compare = commands.add_parser(
        "compare", help="Run a paired comparison or compare saved runs"
    )
    _options(compare)
    select = compare.add_mutually_exclusive_group(required=True)
    select.add_argument("--agents")
    select.add_argument("--runs", type=Path, nargs="+")
    export = commands.add_parser(
        "export", help="Re-export JSON reports and CSV from a checkpoint"
    )
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--output", type=Path)
    audit = commands.add_parser("audit", help="Check development and held-out overlap")
    audit.add_argument("--dataset", type=Path, required=True, help="Held-out dataset")
    audit.add_argument("--reference", type=Path, action="append", default=[])
    note = commands.add_parser(
        "record-contamination", help="Record tuning informed by a held-out run"
    )
    note.add_argument("checkpoint", type=Path)
    note.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    try:
        _dispatch(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Completed cases are in the checkpoint.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "audit":
        hidden = load_scenarios(args.dataset, split=DatasetSplit.HELD_OUT)
        print(_audit(args, hidden).model_dump_json(indent=2))
        return
    if args.command == "record-contamination":
        run = load_run(args.checkpoint)
        if run.manifest.split != DatasetSplit.HELD_OUT or not args.reason.strip():
            raise ValueError(
                "A contamination note requires a held-out checkpoint and a reason"
            )
        note = ContaminationNote(
            recorded_at=datetime.now(UTC),
            agent_version=agent_version(),
            reason=args.reason.strip(),
        )
        save_run(
            args.checkpoint,
            run.model_copy(update={"contamination": (*run.contamination, note)}),
        )
        print(args.checkpoint)
        return
    if args.command == "export":
        run = load_run(args.checkpoint)
        _exports(run, args.output or args.checkpoint.parent)
        print(args.output or args.checkpoint.parent)
        return
    if args.command == "compare" and args.runs:
        output = json.dumps(
            comparison([load_run(path) for path in args.runs]), indent=2
        )
        if args.output:
            write_atomic(args.output / "comparison.json", output + "\n")
        print(output)
        return
    if args.resume and args.output is None:
        raise ValueError("Resume requires the original --output directory")
    if args.retry_infrastructure and not args.resume:
        raise ValueError("--retry-infrastructure requires --resume")
    root = args.output or Path(".awt-runs") / uuid4().hex
    scenarios, audit = _load(args)
    if args.command == "run":
        _run(args, args.agent, root, scenarios, audit)
        print(root.resolve())
        return
    names = [AgentName(value.strip()) for value in args.agents.split(",")]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Choose at least two distinct agents")
    runs = [_run(args, name, root / name.value, scenarios, audit) for name in names]
    write_atomic(
        root / "comparison.json", json.dumps(comparison(runs), indent=2) + "\n"
    )
    print(root.resolve())


if __name__ == "__main__":
    main()
