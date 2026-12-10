"""Authenticated, local FastAPI service for the benchmark operator."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import SecretStr

from ..benchmarking.agent_config import MOCK_PLAN, agent_configuration
from ..benchmarking.records import AgentName, BenchmarkRun
from ..environment.models import Identifier, Record
from ..scenarios import DatasetSplit, load_scenarios
from ..scenarios.models import Difficulty
from .library import LaunchRequest, QueueFull, RunLibrary
from .results import RunOverview, RunResults, ScenarioTrace, run_results, scenario_trace


class Settings(Record):
    operator_token: SecretStr
    run_root: Path = Path(".awt-runs")
    development_dataset: Path = Path("scenarios/development")
    mock_plan: Path = MOCK_PLAN

    @classmethod
    def from_environment(cls) -> Settings:
        return cls(
            operator_token=SecretStr(os.environ.get("AWT_OPERATOR_TOKEN", "")),
            run_root=Path(os.environ.get("AWT_RUN_ROOT", ".awt-runs")),
            development_dataset=Path(
                os.environ.get("AWT_DEVELOPMENT_DATASET", "scenarios/development")
            ),
            mock_plan=Path(os.environ.get("AWT_MOCK_PLAN", str(MOCK_PLAN))),
        )


class ScenarioOption(Record):
    scenario_id: str
    family: str
    difficulty: Difficulty


class AgentOption(Record):
    name: AgentName
    available: bool
    offline: bool


class RunComparison(Record):
    runs: tuple[RunResults, ...]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings.from_environment()
    token = settings.operator_token.get_secret_value()
    if len(token) < 16:
        raise ValueError("Set AWT_OPERATOR_TOKEN to a secret of at least 16 characters")
    scenarios = load_scenarios(
        settings.development_dataset, split=DatasetSplit.DEVELOPMENT
    )
    known_ids = {case.scenario_id for case in scenarios}
    library = RunLibrary(settings.run_root, scenarios, settings.mock_plan)
    bearer = HTTPBearer(auto_error=False)

    def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if credentials is None or not compare_digest(
            credentials.credentials.encode(), token.encode()
        ):
            raise HTTPException(
                401,
                "Operator authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            library.close()

    app = FastAPI(
        title="AgentWindTunnel Operator API",
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        dependencies=[Depends(authorize)],
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request fields"}
        )

    def find(run_id: str) -> tuple[RunOverview, BenchmarkRun | None]:
        result = library.get(run_id)
        if result is None:
            raise HTTPException(404, "Run not found")
        return result

    def recorded(run_id: str) -> tuple[RunOverview, BenchmarkRun]:
        overview, checkpoint = find(run_id)
        if checkpoint is None:
            raise HTTPException(409, "Results are not available yet")
        return overview, checkpoint

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/scenarios")
    def list_scenarios() -> list[ScenarioOption]:
        return [
            ScenarioOption(
                scenario_id=case.scenario_id,
                family=case.scenario_family,
                difficulty=case.difficulty,
            )
            for case in scenarios
        ]

    @app.get("/agents")
    def list_agents() -> list[AgentOption]:
        options = []
        for name in AgentName:
            try:
                agent_configuration(name, DatasetSplit.DEVELOPMENT, settings.mock_plan)
                ready = True
            except OSError, ValueError:
                ready = False
            options.append(
                AgentOption(
                    name=name,
                    available=ready,
                    offline=name in {AgentName.MOCK, AgentName.SCRIPTED},
                )
            )
        return options

    @app.post("/runs", status_code=202)
    def launch(request: LaunchRequest) -> RunOverview:
        if set(request.scenario_ids) - known_ids:
            raise HTTPException(422, "Unknown development scenario")
        try:
            return library.launch(request)
        except QueueFull as error:
            raise HTTPException(429, "Benchmark queue is full") from error
        except (OSError, ValueError) as error:
            raise HTTPException(422, "Agent configuration is unavailable") from error

    @app.get("/runs")
    def list_runs() -> list[RunOverview]:
        return library.list()

    @app.get("/runs/{run_id}")
    def status(run_id: str) -> RunOverview:
        return find(run_id)[0]

    @app.get("/runs/{run_id}/results")
    def results(run_id: str) -> RunResults:
        return run_results(*recorded(run_id))

    @app.get("/runs/{run_id}/scenarios/{scenario_id}/trace")
    def trace(run_id: str, scenario_id: Identifier) -> ScenarioTrace:
        _, checkpoint = recorded(run_id)
        for case in checkpoint.results:
            if case.scenario_id == scenario_id:
                return scenario_trace(case)
        raise HTTPException(404, "Recorded scenario not found")

    @app.get("/compare")
    def compare(
        run_id: Annotated[list[str], Query(min_length=2, max_length=4)],
    ) -> RunComparison:
        if len(set(run_id)) != len(run_id):
            raise HTTPException(422, "Choose distinct runs")
        pairs = [recorded(item) for item in run_id]
        first = pairs[0][1].manifest
        for _, checkpoint in pairs[1:]:
            current = checkpoint.manifest
            if (
                current.dataset_sha256 != first.dataset_sha256
                or current.cases != first.cases
                or current.seed != first.seed
                or current.limits != first.limits
            ):
                raise HTTPException(
                    409,
                    "Compare runs with the same dataset, selection, seed and limits",
                )
        return RunComparison(
            runs=tuple(run_results(overview, run) for overview, run in pairs)
        )

    return app
