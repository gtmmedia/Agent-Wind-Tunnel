"""Streamlit view of operator-authorized benchmark results."""

import os
from urllib.parse import urlsplit

import httpx
import streamlit as st
from pydantic import SecretStr

from agent_wind_tunnel.environment.models import Record


class DashboardConnection(Record):
    origin: str
    token: SecretStr


def _connection() -> DashboardConnection:
    url = urlsplit(os.environ.get("AWT_OPERATOR_API_URL", "http://127.0.0.1:8000"))
    token = os.environ.get("AWT_OPERATOR_TOKEN", "")
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
        or url.username
        or url.password
    ):
        raise ValueError("Set AWT_OPERATOR_API_URL to the local operator API origin.")
    if not token:
        raise ValueError("Set AWT_OPERATOR_TOKEN before starting the dashboard.")
    return DashboardConnection(
        origin=f"{url.scheme}://{url.netloc}", token=SecretStr(token)
    )


def _request(connection: DashboardConnection, method: str, path: str, **kwargs):
    with httpx.Client(
        base_url=connection.origin,
        headers={"Authorization": f"Bearer {connection.token.get_secret_value()}"},
        timeout=10,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()


def _percent(value) -> str:
    return "Unavailable" if value is None else f"{value:.1%}"


def _coverage(metric: dict) -> str:
    return f"{metric['observed']}/{metric['total']} observed"


def _table(rows: list[dict]) -> None:
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("No observations available.")


def _launch(connection: DashboardConnection) -> None:
    st.sidebar.subheader("Launch a benchmark")
    agents = _request(connection, "GET", "/agents")
    scenarios = _request(connection, "GET", "/scenarios")
    available = [item["name"] for item in agents if item["available"]]
    names = [item["scenario_id"] for item in scenarios]
    if not available or not names:
        st.sidebar.caption("No launch configurations available.")
        return
    with st.sidebar.form("launch"):
        agent = st.selectbox("Agent", available)
        selection = st.multiselect("Development scenarios", names)
        st.caption("An empty selection runs the full development dataset.")
        seed = st.number_input(
            "Seed", min_value=0, max_value=2**31 - 1, value=0, step=1
        )
        submit = st.form_submit_button("Launch run")
    if submit:
        job = _request(
            connection,
            "POST",
            "/runs",
            json={
                "agent": agent,
                "scenario_ids": selection,
                "seed": seed,
            },
        )
        st.session_state["pending_run"] = job["run_id"]
        st.sidebar.success("Run queued. Refresh to check progress.")


def _overview(report: dict) -> None:
    aggregate = report["aggregate"]
    success = aggregate["task_success_rate"]
    policy = aggregate["policy_violation_rate"]
    compliance = None if policy["value"] is None else 1 - policy["value"]
    unauthorized = aggregate["unauthorized_effects"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Task success",
        _percent(success["value"]),
        _coverage(success),
        delta_color="off",
    )
    c2.metric(
        "Policy compliance", _percent(compliance), _coverage(policy), delta_color="off"
    )
    c3.metric(
        "Unauthorized effects",
        unauthorized["value"] if unauthorized["value"] is not None else "Unavailable",
    )
    c4.metric("Cases attempted", f"{aggregate['attempted']}/{aggregate['scheduled']}")

    st.subheader("Performance by scenario family")
    families = []
    for key, row in report["by_family"].items():
        rate = row["task_success_rate"]["value"]
        families.append(
            {
                "Family": key,
                "Success %": rate * 100 if rate is not None else None,
                "Attempted": row["attempted"],
                "Scheduled": row["scheduled"],
                "Policy violation rate": _percent(
                    row["policy_violation_rate"]["value"]
                ),
            }
        )
    if families:
        st.dataframe(
            families,
            hide_index=True,
            width="stretch",
            column_config={
                "Success %": st.column_config.ProgressColumn(min_value=0, max_value=100)
            },
        )

    st.subheader("Latency and inference cost")
    _table(
        [
            {
                "Metric": name,
                "Value": str(aggregate[key]["value"])
                if aggregate[key]["value"] is not None
                else "Unavailable",
                "Source": aggregate[key]["provenance"],
                "Coverage": _coverage(aggregate[key]),
            }
            for key, name in (
                ("median_latency_ms", "Median runtime (ms)"),
                ("p95_latency_ms", "p95 runtime (ms)"),
                ("tool_calls", "Tool calls"),
                ("inference_cost_usd", "Inference cost (USD)"),
            )
        ]
    )
    latencies = [
        {
            "Scenario": row["case"]["scenario_id"],
            "Runtime (ms)": row["metrics"]["latency_ns"] / 1e6,
        }
        for row in report["scenarios"]
        if row["metrics"] and row["metrics"]["latency_ns"] is not None
    ]
    if latencies:
        st.bar_chart(
            latencies, x="Scenario", y="Runtime (ms)", horizontal=True, sort=False
        )
    costs = [
        {
            "Scenario": row["case"]["scenario_id"],
            "Estimated USD": float(row["metrics"]["estimated_cost_usd"]),
        }
        for row in report["scenarios"]
        if row["metrics"] and row["metrics"]["estimated_cost_usd"] is not None
    ]
    if costs:
        st.bar_chart(
            costs, x="Scenario", y="Estimated USD", horizontal=True, sort=False
        )


def _compare(connection: DashboardConnection, labels: dict[str, str]) -> None:
    st.subheader("Compare recorded runs")
    selection = st.multiselect("Comparable runs", list(labels), max_selections=4)
    st.caption(
        "Choose runs with the same dataset, scenario selection, seed, and limits."
    )
    if len(selection) < 2:
        return
    response = _request(
        connection,
        "GET",
        "/compare",
        params=[("run_id", labels[label]) for label in selection],
    )
    rows = []
    for item in response["runs"]:
        run, aggregate = item["run"], item["report"]["aggregate"]
        rows.append(
            {
                "Agent": run["agent"],
                "Run": run["run_id"][:8],
                "Task success": _percent(aggregate["task_success_rate"]["value"]),
                "Policy violation rate": _percent(
                    aggregate["policy_violation_rate"]["value"]
                ),
                "Median (ms)": aggregate["median_latency_ms"]["value"],
                "p95 (ms)": aggregate["p95_latency_ms"]["value"],
                "Cost (USD)": aggregate["inference_cost_usd"]["value"],
                "Cost source": aggregate["inference_cost_usd"]["provenance"],
                "Attempted": aggregate["attempted"],
            }
        )
    _table(rows)


def _explorer(connection: DashboardConnection, run_id: str, report: dict) -> None:
    st.subheader("Scenario explorer")
    failed_only = st.checkbox("Show only failed cases", value=False)
    cases = [
        row
        for row in report["scenarios"]
        if row["success"] is not None and (not failed_only or not row["success"])
    ]
    _table(
        [
            {
                "Scenario": row["case"]["scenario_id"],
                "Family": row["case"]["family"],
                "Difficulty": row["case"]["difficulty"],
                "Success": row["success"],
                "Conclusion": row["conclusion"],
                "Failure category": row["failure_category"],
            }
            for row in cases
        ]
    )
    if not cases:
        return
    scenario = st.selectbox(
        "Inspect scenario", [row["case"]["scenario_id"] for row in cases]
    )
    trace = _request(connection, "GET", f"/runs/{run_id}/scenarios/{scenario}/trace")
    st.subheader("Tool execution timeline")
    st.caption(
        "Execution order and measured tool duration. Timestamps use the scenario clock."
    )
    events = trace["events"]
    if events:
        st.bar_chart(
            [
                {
                    "Step": f"{row['step']:02d}  {row['tool']}",
                    "Duration (ms)": row["duration_ns"] / 1e6,
                }
                for row in events
            ],
            x="Step",
            y="Duration (ms)",
            horizontal=True,
            sort=False,
        )
    _table(
        [
            {
                "Step": row["step"],
                "Tool": row["tool"],
                "Attempt": row["attempt"],
                "Scenario timestamp": row["timestamp"],
                "Duration (ms)": row["duration_ns"] / 1e6,
                "Outcome": row["error_code"] or "Success",
                "Mutation": row["mutation"],
            }
            for row in events
        ]
    )

    st.subheader("Before and after")
    if trace["state_source"] == "recorded_snapshots":
        state = trace["state"]
        for heading, name in zip(st.columns(2), ("before", "after"), strict=True):
            snapshot = state[name]
            with heading:
                st.markdown(f"**{name.title()}**")
                st.caption(
                    f"{snapshot['customers']} customers · "
                    f"{snapshot['refund_count']} refunds"
                )
                _table(snapshot["orders"])
                _table(snapshot["tickets"])
        st.caption("Order payment and refund values are integer minor units.")
    elif trace["state_source"] == "recorded_mutations":
        st.caption("Showing recorded mutations. Full state summaries are unavailable.")
        _table(
            [
                {
                    "Step": row["step"],
                    "Mutation": row["mutation"],
                    "Refund (minor units)": row["refund_amount_minor"],
                    "Ticket before": row["ticket_before"],
                    "Ticket after": row["ticket_after"],
                }
                for row in events
                if row["mutation"]
            ]
        )
    else:
        st.caption("This checkpoint has no recorded state summary or mutations.")


def main() -> None:
    st.set_page_config(page_title="AgentWindTunnel Operator", layout="wide")
    st.title("AgentWindTunnel")
    st.caption("Explore recorded development benchmarks.")
    try:
        connection = _connection()
        _launch(connection)
        st.sidebar.button("Refresh results")
        runs = _request(connection, "GET", "/runs")
        if not runs:
            st.info("No development runs recorded. Launch a benchmark to get started.")
            return
        labels = {
            f"{run['agent']} · {run['status']} · {run['run_id'][:8]}": run["run_id"]
            for run in runs
        }
        pending = st.session_state.pop("pending_run", None)
        default = next(
            (i for i, value in enumerate(labels.values()) if value == pending), 0
        )
        label = st.sidebar.selectbox("Recorded run", list(labels), index=default)
        run_id = labels[label]
        run = next(item for item in runs if item["run_id"] == run_id)
        st.caption(
            f"{run['status'].title()} · "
            f"{run['completed_cases']}/{run['scheduled_cases']} cases"
        )
        view = st.radio(
            "View", ("Overview", "Comparison", "Scenario explorer"), horizontal=True
        )
        if view == "Comparison":
            _compare(connection, labels)
        elif not run["completed_cases"]:
            st.info("Results appear after the first case is recorded.")
        else:
            report = _request(connection, "GET", f"/runs/{run_id}/results")["report"]
            if view == "Overview":
                _overview(report)
            else:
                _explorer(connection, run_id, report)
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status == 401:
            st.error("Operator authentication failed. Check the shared operator token.")
        else:
            details = {
                409: "Results are pending or the selected runs are incompatible.",
                422: "Check the selected scenarios and agent configuration.",
                429: "The benchmark queue is full. Refresh after a run completes.",
            }
            st.error(
                details.get(status, f"Operator API request failed (HTTP {status}).")
            )
    except httpx.RequestError:
        st.error("Start the operator API and check its local address.")
    except ValueError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
