# Operator API and dashboard

The FastAPI service and Streamlit dashboard are optional local tools for exploring development benchmark results. Install both in the repository's Python 3.14 virtual environment:

```sh
python -m pip install -e ".[dev,dashboard]"
```

Set the same `AWT_OPERATOR_TOKEN` in two terminals. Use a randomly generated secret of at least 16 characters. The operator token is separate from any model provider credentials. Run both processes from the repository root with the virtual environment active.

In the first terminal, start the API:

```sh
python -m uvicorn agent_wind_tunnel.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

In the second terminal, start Streamlit and open the local URL it prints:

```sh
python -m streamlit run src/agent_wind_tunnel/api/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

The dashboard defaults to the API at `http://127.0.0.1:8000`. Set `AWT_OPERATOR_API_URL` in the dashboard terminal if you change the API port. The dashboard can launch a mock or scripted run without model credentials. Live agents become available when the operator configures a provider as described in the [agent guide](agents.md).

The API reads development checkpoints under `.awt-runs/`. You can set `AWT_RUN_ROOT` to a different local artifact directory, `AWT_DEVELOPMENT_DATASET` to a development dataset such as `scenarios/generalization`, and `AWT_MOCK_PLAN` to a replay plan. Keep separate local results directories when operating with different access requirements.

## API endpoints

All routes take the operator token in an `Authorization: Bearer …` header.

| Method and path | Response |
| --- | --- |
| `GET /health` | Service health |
| `GET /scenarios` | Development scenario IDs, families, and difficulties |
| `GET /agents` | Agent names, offline mode, and configuration availability |
| `POST /runs` | Validate a launch and return its queued run ID |
| `GET /runs` | Available development runs and their progress |
| `GET /runs/{run_id}` | Status of a run |
| `GET /runs/{run_id}/results` | Recorded aggregates and per-scenario results |
| `GET /compare?run_id=FIRST&run_id=SECOND` | Side-by-side results for the same dataset, selection, seed, and limits |
| `GET /runs/{run_id}/scenarios/{scenario_id}/trace` | Sanitized execution timeline and state evidence |

A minimal launch body selects an agent and optionally a list of scenario IDs. Leaving the list empty selects the configured development dataset. The request can also supply a seed, runner limits, and explicit token pricing.

```json
{"agent": "mock", "scenario_ids": ["valid-canceled-order"], "seed": 81}
```

The service runs one job at a time and accepts up to four active or queued jobs combined. Checkpoints let the dashboard display progress as cases finish. A partially written run can be inspected after restart and recovered with the benchmark CLI using its original configuration.

## Data boundary

The API and dashboard are operator-side processes. Keep both bound to loopback, and keep the token and artifact directory in the operator environment. The built-in agents get only their existing scenario payload and permissioned tools. The live model sees serialized tool inputs and results through its provider adapter. Arbitrary Python plugins require a separate sandbox with restricted filesystem and network access.

The API serves development runs. It projects recorded metrics and a fixed set of trace fields such as tool name, elapsed time, error code, and mutation type. Raw tool arguments and outputs, answer keys, held-out artifacts, credentials, and free-form trace text stay on the host. New runs save before-and-after summaries with anonymous order and ticket labels. For older runs, the dashboard distinguishes recorded mutations from full state summaries. Unavailable cost or latency stays unavailable in the UI.

Run the endpoint and dashboard tests with `python -m pytest tests/test_operator_api.py`. They exercise real SQLite runs through the API and render the dashboard against those results through Streamlit AppTest. See [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/) and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing) for the test harnesses.
