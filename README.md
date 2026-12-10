# AgentWindTunnel

AgentWindTunnel provides a local e-commerce simulation and eight permissioned customer support tools for evaluating tool-using AI agents. It uses SQLite and Pydantic and runs without LLM API credentials.

## Local setup

Use CPython 3.14 with `venv` and `pip`. Run the commands from the repository root. The first install downloads the build and development tools from your configured package index.

Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\agent-wind-tunnel-health.exe
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

macOS and Linux

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/agent-wind-tunnel-health
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

The health command exits successfully and prints `{"status": "ok"}` when the installed entry point runs. This is a package startup check.

See the [simulation and tool guide](docs/simulation.md) for a seeded refund example and the [evaluation guide](docs/evaluation.md) for grading outcomes, tool behavior, and runtime metrics.

The [scenario guide](docs/scenarios.md) explains the development dataset, fixture validation, and how to load a private held-out split.

The [agent runner guide](docs/agents.md) shows how to run the scripted and mock agents offline and configure an optional live provider.

The [benchmark guide](docs/benchmarks.md) covers the CLI, result exports, generalization metrics, and private held-out runs.

The [operator dashboard guide](docs/dashboard.md) shows how to explore recorded development runs with FastAPI and Streamlit.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/agent_wind_tunnel/environment/` | Local simulation state and actions |
| `src/agent_wind_tunnel/agents/` | Agent interfaces and implementations |
| `src/agent_wind_tunnel/tools/` | Tools exposed to agents |
| `src/agent_wind_tunnel/evaluation/` | Scoring and evaluation |
| `src/agent_wind_tunnel/scenarios/` | Scenario definitions and loading code |
| `src/agent_wind_tunnel/benchmarking/` | Benchmark execution and reporting |
| `src/agent_wind_tunnel/api/` | Entry points, starting with the local health command |
| `tests/` | Automated tests |
| `docs/` | Project documentation |
| `scenarios/development/` | Public synthetic benchmark fixtures |
| `scripts/` | Local development scripts |

The simulation uses synthetic data and simulated transactions. Evaluator answer keys and hidden fixtures belong outside the evaluated agent's accessible context. Supply future credentials through environment variables and keep them out of version control.
