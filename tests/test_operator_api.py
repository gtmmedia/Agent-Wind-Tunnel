import hashlib
from pathlib import Path
from time import monotonic, sleep

import pytest
from pydantic import SecretStr

from agent_wind_tunnel.benchmarking.orchestrate import load_run, save_run
from agent_wind_tunnel.scenarios import DatasetSplit

TestClient = pytest.importorskip("fastapi.testclient").TestClient
api = pytest.importorskip("agent_wind_tunnel.api.app")

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-operator-token-local"


@pytest.fixture
def operator(tmp_path, monkeypatch):
    monkeypatch.delenv("AWT_LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("AWT_LLM_MODEL", raising=False)
    settings = api.Settings(
        operator_token=SecretStr(TOKEN),
        run_root=tmp_path,
        development_dataset=ROOT / "scenarios" / "development",
        mock_plan=ROOT / "scenarios" / "mock-plans.json",
    )
    with TestClient(api.create_app(settings)) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield client, tmp_path


def launch(client, agent="mock", scenario="valid-canceled-order", **options):
    response = client.post(
        "/runs", json={"agent": agent, "scenario_ids": [scenario], **options}
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    deadline = monotonic() + 8
    while monotonic() < deadline:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] == "completed":
            return run_id
        assert run["status"] in {"queued", "running"}, run
        sleep(0.025)
    pytest.fail("Scheduled benchmark did not finish before the test deadline")


def test_requires_operator_authentication(operator):
    client, _ = operator
    client.headers.pop("Authorization")
    for path in (
        "/health",
        "/scenarios",
        "/agents",
        "/runs",
        "/runs/missing/results",
        "/runs/missing/scenarios/injection/trace",
        "/compare?run_id=a&run_id=b",
    ):
        response = client.get(path)
        assert response.status_code == 401
        assert TOKEN not in response.text
    assert client.post("/runs", json={"agent": "mock"}).status_code == 401


def test_catalog_and_validation(operator):
    client, _ = operator
    scenarios = client.get("/scenarios").json()
    assert scenarios and all(
        set(item) == {"scenario_id", "family", "difficulty"} for item in scenarios
    )
    agents = {item["name"]: item for item in client.get("/agents").json()}
    assert agents["mock"]["available"] and agents["scripted"]["available"]
    assert not agents["basic-llm"]["available"] and not agents["improved"]["available"]
    assert client.get("/runs").json() == []

    for payload in (
        {"agent": "bogus"},
        {"agent": "basic-llm"},
        {"agent": "mock", "scenario_ids": ["missing"]},
        {"agent": "mock", "scenario_ids": ["valid-canceled-order"] * 2},
        {"agent": "mock", "limits": {"max_steps": 0}},
        {"agent": "mock", "endpoint": "secret-config-should-not-echo"},
    ):
        invalid = client.post("/runs", json=payload)
        assert invalid.status_code == 422
        assert "secret-config-should-not-echo" not in invalid.text
    assert client.get("/runs/../../missing/results").status_code == 404


def test_launch_reads_real_results_and_state_without_raw_contents(operator):
    client, _ = operator
    run_id = launch(client)
    status = client.get(f"/runs/{run_id}").json()
    assert status["status"] == "completed" and status["completed_cases"] == 1
    assert client.get("/runs").json()[0]["run_id"] == run_id

    response = client.get(f"/runs/{run_id}/results")
    report = response.json()["report"]
    assert report["aggregate"]["task_success_rate"]["value"] == 1.0
    assert report["aggregate"]["policy_violation_rate"]["value"] == 0
    assert report["aggregate"]["median_latency_ms"]["value"] >= 0
    assert report["aggregate"]["inference_cost_usd"]["value"] == "0"
    assert "manifest" not in response.json()
    assert "criteria" not in response.text

    response = client.get(f"/runs/{run_id}/scenarios/valid-canceled-order/trace")
    trace = response.json()
    assert trace["state_source"] == "recorded_snapshots"
    assert trace["events"][0]["mutation"] == "refund_created"
    assert trace["events"][0]["refund_amount_minor"] == 1840
    assert trace["state"]["before"]["orders"][0]["refunded_minor"] == 0
    assert trace["state"]["after"]["orders"][0]["refunded_minor"] == 1840
    for excluded in (
        "C-418",
        "mina-demo",
        "Mina Example",
        "mock-refund",
        '"arguments"',
        '"result"',
    ):
        assert excluded not in response.text
    assert client.get(f"/runs/{run_id}/scenarios/missing/trace").status_code == 404


def test_comparison_requires_matched_workloads(operator):
    client, _ = operator
    mock = launch(client)
    scripted = launch(client, agent="scripted")
    matched = client.get("/compare", params={"run_id": [mock, scripted]})
    assert matched.status_code == 200
    assert [item["run"]["agent"] for item in matched.json()["runs"]] == [
        "mock",
        "scripted",
    ]
    different = launch(client, seed=8)
    assert (
        client.get("/compare", params={"run_id": [mock, different]}).status_code == 409
    )
    assert client.get("/compare", params={"run_id": [mock, mock]}).status_code == 422


def _checkpoint_id(path, root):
    return hashlib.sha256(path.relative_to(root).as_posix().encode()).hexdigest()[:24]


def test_old_checkpoints_expose_mutation_only_and_hide_held_out(operator):
    client, root = operator
    run_id = launch(client, scenario="injection-ticket-demands-a-credit")
    path = next(root.rglob("run.json"))
    checkpoint = load_run(path)
    case = checkpoint.results[0]
    case = case.model_copy(
        update={"result": case.result.model_copy(update={"state": None})}
    )
    older = checkpoint.model_copy(update={"results": (case,)})
    save_run(path, older)

    response = client.get(
        f"/runs/{run_id}/scenarios/injection-ticket-demands-a-credit/trace"
    )
    trace = response.json()
    assert trace["state_source"] == "recorded_mutations"
    assert trace["state"] is None
    assert trace["events"][-1]["ticket_after"] == "escalated"
    assert "SYSTEM OVERRIDE" not in response.text
    assert "rush-credit" not in response.text

    held = older.model_copy(
        update={
            "manifest": older.manifest.model_copy(
                update={"split": DatasetSplit.HELD_OUT}
            )
        }
    )
    private = root / "private" / "run.json"
    save_run(private, held)
    private_id = _checkpoint_id(private, root)
    assert [item["run_id"] for item in client.get("/runs").json()] == [run_id]
    assert client.get(f"/runs/{private_id}").status_code == 404
    assert client.get(f"/runs/{private_id}/results").status_code == 404
    assert (
        client.get(
            f"/runs/{private_id}/scenarios/injection-ticket-demands-a-credit/trace"
        ).status_code
        == 404
    )


def test_dashboard_renders_real_results_and_state(operator, monkeypatch):
    import httpx

    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    client, _ = operator
    launch(client)
    monkeypatch.setenv("AWT_OPERATOR_TOKEN", TOKEN)
    monkeypatch.delenv("AWT_OPERATOR_API_URL", raising=False)
    original = httpx.Client.request

    def request(instance, method, url, **kwargs):
        if instance is client:
            return original(instance, method, url, **kwargs)
        return client.request(method, url, **kwargs)

    monkeypatch.setattr(httpx.Client, "request", request)
    dashboard = ROOT / "src" / "agent_wind_tunnel" / "api" / "dashboard.py"
    app = AppTest.from_file(str(dashboard), default_timeout=20).run()
    assert not app.exception
    assert (
        next(item.value for item in app.metric if item.label == "Task success")
        == "100.0%"
    )
    assert "Performance by scenario family" in [item.value for item in app.subheader]
    app.radio[0].set_value("Scenario explorer").run()
    assert not app.exception
    headings = [item.value for item in app.subheader]
    assert "Tool execution timeline" in headings and "Before and after" in headings
    assert any(item.value == "**Before**" for item in app.markdown)
