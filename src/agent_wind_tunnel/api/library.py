"""Local development run library and a bounded operator launch queue."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import uuid4

from pydantic import Field, model_validator

from ..benchmarking.agent_config import agent_configuration
from ..benchmarking.orchestrate import execute, load_run, prepare_manifest
from ..benchmarking.records import AgentName, BenchmarkRun, Manifest
from ..benchmarking.runner import RunLimits
from ..environment.models import Identifier, Record
from ..evaluation.models import TokenPricing
from ..scenarios import DatasetSplit, Scenario
from .results import RunOverview, RunStatus


class LaunchLimits(RunLimits):
    max_steps: Annotated[int, Field(strict=True, ge=1, le=64)] = 16
    max_tool_calls: Annotated[int, Field(strict=True, ge=1, le=128)] = 24
    timeout_seconds: Annotated[float, Field(ge=0.1, le=120)] = 30.0


class LaunchRequest(Record):
    agent: AgentName
    scenario_ids: Annotated[tuple[Identifier, ...], Field(max_length=100)] = ()
    seed: Annotated[int, Field(strict=True, ge=-(2**63), lt=2**63)] = 0
    limits: LaunchLimits = LaunchLimits()
    pricing: TokenPricing | None = None

    @model_validator(mode="after")
    def unique_selection(self) -> LaunchRequest:
        if len(set(self.scenario_ids)) != len(self.scenario_ids):
            raise ValueError("Scenario IDs must be unique")
        return self


@dataclass(frozen=True, slots=True)
class _Job:
    manifest: Manifest
    started_at: datetime
    status: RunStatus


class QueueFull(Exception):
    """Another operator run is already queued or running."""


class RunLibrary:
    def __init__(
        self, root: Path, scenarios: tuple[Scenario, ...], mock_plan: Path
    ) -> None:
        self.root = root.resolve()
        self.scenarios = scenarios
        self.mock_plan = mock_plan
        self._jobs: dict[str, _Job] = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        self._executor.shutdown()

    def _run_id(self, path: Path) -> str:
        return hashlib.sha256(
            path.relative_to(self.root).as_posix().encode()
        ).hexdigest()[:24]

    def _checkpoints(self) -> dict[str, BenchmarkRun]:
        checkpoints = {}
        for path in self.root.rglob("run.json"):
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(self.root) or not resolved.is_file():
                    continue
                checkpoint = load_run(resolved)
            except OSError, ValueError:
                continue
            if checkpoint.manifest.split == DatasetSplit.DEVELOPMENT:
                checkpoints[self._run_id(resolved)] = checkpoint
        return checkpoints

    def get(self, run_id: str) -> tuple[RunOverview, BenchmarkRun | None] | None:
        with self._lock:
            job = self._jobs.get(run_id)
        checkpoint = self._checkpoints().get(run_id)
        if job is None and checkpoint is None:
            return None
        return self._overview(run_id, job, checkpoint), checkpoint

    def list(self) -> list[RunOverview]:
        checkpoints = self._checkpoints()
        with self._lock:
            jobs = dict(self._jobs)
        summaries = [
            self._overview(run_id, jobs.get(run_id), checkpoints.get(run_id))
            for run_id in checkpoints.keys() | jobs.keys()
        ]
        return sorted(
            summaries, key=lambda run: (run.started_at, run.run_id), reverse=True
        )

    @staticmethod
    def _overview(
        run_id: str, job: _Job | None, checkpoint: BenchmarkRun | None
    ) -> RunOverview:
        if job is not None:
            status = job.status
            started = job.started_at
            manifest = job.manifest
        else:
            assert checkpoint is not None
            manifest = checkpoint.manifest
            started = checkpoint.started_at
            status = (
                "completed"
                if len(checkpoint.results) == len(manifest.cases)
                else "interrupted"
            )
        return RunOverview(
            run_id=run_id,
            status=status,
            started_at=started,
            agent=manifest.agent,
            completed_cases=len(checkpoint.results) if checkpoint else 0,
            scheduled_cases=len(manifest.cases),
        )

    def launch(self, request: LaunchRequest) -> RunOverview:
        factory, model, plan = agent_configuration(
            request.agent, DatasetSplit.DEVELOPMENT, self.mock_plan
        )
        manifest = prepare_manifest(
            self.scenarios,
            agent=request.agent,
            seed=request.seed,
            limits=request.limits,
            selected=request.scenario_ids,
            pricing=request.pricing,
            model=model,
            mock_plan_sha256=plan,
        )
        path = self.root / f"operator-{uuid4().hex}" / "run.json"
        run_id = self._run_id(path)
        started = datetime.now(UTC)
        job = _Job(manifest, started, "queued")

        def work() -> None:
            with self._lock:
                self._jobs[run_id] = _Job(manifest, started, "running")
            try:
                execute(path, manifest, self.scenarios, factory)
            except Exception:
                with self._lock:
                    self._jobs[run_id] = _Job(manifest, started, "failed")
            else:
                with self._lock:
                    del self._jobs[run_id]

        with self._lock:
            if (
                sum(job.status in {"queued", "running"} for job in self._jobs.values())
                >= 4
            ):
                raise QueueFull
            self._jobs[run_id] = job
            self._executor.submit(work)
        return self._overview(run_id, job, None)
