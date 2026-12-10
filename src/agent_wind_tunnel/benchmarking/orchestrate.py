"""Select isolated cases and checkpoint each completed result."""

import hashlib
import os
import random
import subprocess
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..agents.contracts import Agent
from ..evaluation.models import TokenPricing
from ..scenarios import Scenario, dataset_fingerprint
from ..scenarios.audit import SplitAudit
from .records import AgentName, BenchmarkRun, Case, CaseResult, Manifest, ModelConfig
from .runner import RunLimits, run_agent


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_run(path: Path, run: BenchmarkRun) -> None:
    write_atomic(
        path, run.model_dump_json(indent=2, exclude_computed_fields=True) + "\n"
    )


def load_run(path: Path) -> BenchmarkRun:
    return BenchmarkRun.model_validate_json(path.read_text(encoding="utf-8"))


def agent_version() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip() or None


def prepare_manifest(
    scenarios: tuple[Scenario, ...],
    *,
    agent: AgentName,
    seed: int,
    limits: RunLimits,
    selected: tuple[str, ...] = (),
    sample: int | None = None,
    model: ModelConfig | None = None,
    pricing: TokenPricing | None = None,
    mock_plan_sha256: str | None = None,
    split_audit: SplitAudit | None = None,
    overlap_review: str | None = None,
) -> Manifest:
    if not scenarios or len({case.split for case in scenarios}) != 1:
        raise ValueError("Select exactly one nonempty dataset split")
    by_id = {case.scenario_id: case for case in scenarios}
    missing = set(selected) - by_id.keys()
    if missing:
        raise ValueError(f"Unknown scenarios: {sorted(missing)}")
    ids = sorted(set(selected) if selected else by_id)
    if sample is not None and not 1 <= sample <= len(ids):
        raise ValueError("Sample size must fit the selected scenarios")
    randomizer = random.Random(seed)
    randomizer.shuffle(ids)
    if sample is not None:
        ids = ids[:sample]
    groups = Counter(
        case.paraphrase_group for case in scenarios if case.paraphrase_group
    )
    cases = tuple(
        Case(
            scenario_id=case.scenario_id,
            family=case.scenario_family,
            difficulty=case.difficulty,
            seed=randomizer.getrandbits(64),
            paraphrase_group=case.paraphrase_group,
            paraphrase_size=groups[case.paraphrase_group],
            counterfactual_pair=case.counterfactual.pair_id
            if case.counterfactual
            else None,
        )
        for case in (by_id[case_id] for case_id in ids)
    )
    return Manifest(
        split=scenarios[0].split,
        dataset_sha256=dataset_fingerprint(scenarios),
        seed=seed,
        cases=cases,
        agent=agent,
        agent_version=agent_version(),
        git_commit=git_commit(),
        model=model,
        limits=limits,
        pricing=pricing,
        mock_plan_sha256=mock_plan_sha256,
        split_audit=split_audit,
        overlap_review=overlap_review,
    )


def execute(
    path: Path,
    manifest: Manifest,
    scenarios: tuple[Scenario, ...],
    create_agent: Callable[[Scenario, int], Agent],
    *,
    resume: bool = False,
    retry_infrastructure: bool = False,
) -> BenchmarkRun:
    if dataset_fingerprint(scenarios) != manifest.dataset_sha256:
        raise ValueError("Scenario dataset does not match the run manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        run = load_run(path)
        if run.manifest != manifest:
            raise ValueError("Resume configuration differs from the checkpoint")
    else:
        run = BenchmarkRun(started_at=datetime.now(UTC), manifest=manifest)
        # Exclusive creation reserves the run path and refuses accidental overwrite.
        with path.open("x", encoding="utf-8") as handle:
            handle.write(run.model_dump_json(exclude_computed_fields=True))

    by_id = {case.scenario_id: case for case in scenarios}
    completed = {row.scenario_id: row for row in run.results}
    for case in manifest.cases:
        previous = completed.get(case.scenario_id)
        if previous is not None and (
            previous.result is not None or not retry_infrastructure
        ):
            continue
        scenario = by_id[case.scenario_id]
        try:
            result = run_agent(
                scenario,
                create_agent(scenario, case.seed),
                limits=manifest.limits,
                pricing=manifest.pricing,
            )
            row = CaseResult(scenario_id=case.scenario_id, result=result)
        except Exception as error:
            # Keep raw provider errors and credentials out of result artifacts.
            row = CaseResult(
                scenario_id=case.scenario_id, infrastructure_error=type(error).__name__
            )
        completed[case.scenario_id] = row
        run = run.model_copy(
            update={
                "results": tuple(
                    completed[item.scenario_id]
                    for item in manifest.cases
                    if item.scenario_id in completed
                )
            }
        )
        save_run(path, run)
    return run
