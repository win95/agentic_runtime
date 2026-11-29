"""agent-check MCP pre-flight: host URL override, DOWN naming, report rows."""

import importlib.util
from pathlib import Path

import pytest

from app.config import settings
from runtime.tools import mcp_adapter

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "manual" / "agent_check.py"
MAP = (
    '{"task_v2_tasklist_list": {"capability": "lark_tasks"},'
    ' "im_v1_message_list": {"capability": "lark_messaging"}}'
)


@pytest.fixture
def agent_check(monkeypatch):
    # The script force-sets these at import; monkeypatch restores them.
    for key in (
        "DATABASE_URL",
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
        "LANGSMITH_TRACING",
        "CHECKPOINT_ENABLED",
        "HARNESS_SOURCE",
    ):
        monkeypatch.setenv(key, "x")
    spec = importlib.util.spec_from_file_location("agent_check_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(settings, "lark_mcp_tool_capabilities", MAP)
    monkeypatch.setattr(settings, "hotel_mcp_server_url", "")
    return module


def test_override_applies_only_when_url_empty(agent_check, monkeypatch):
    monkeypatch.setattr(settings, "lark_mcp_server_url", "")
    notes = agent_check.apply_mcp_url_overrides(["lark=http://localhost:3003/mcp"])
    assert settings.lark_mcp_server_url == "http://localhost:3003/mcp"
    assert notes

    monkeypatch.setattr(settings, "lark_mcp_server_url", "http://explicit/mcp")
    assert agent_check.apply_mcp_url_overrides(["lark=http://other/mcp"]) == []
    assert settings.lark_mcp_server_url == "http://explicit/mcp"


@pytest.mark.parametrize("bad", ["lark", "lark=", "nope=http://x/mcp"])
def test_override_rejects_malformed(agent_check, bad):
    with pytest.raises(ValueError):
        agent_check.apply_mcp_url_overrides([bad])


def test_down_server_names_exactly_its_mapped_capabilities(agent_check, monkeypatch):
    monkeypatch.setattr(settings, "lark_mcp_server_url", "http://localhost:1/mcp")

    async def _boom(server):
        raise ConnectionError("refused")

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _boom)
    results, _ = agent_check.check_mcp_servers()
    (row,) = results
    assert row["status"] == "DOWN" and row["verdict"] == "FAIL"
    assert "missing capabilities: lark_messaging, lark_tasks" in row["errors"]


def test_down_reason_unwraps_exception_groups(agent_check, monkeypatch):
    monkeypatch.setattr(settings, "lark_mcp_server_url", "http://localhost:1/mcp")

    async def _boom(server):
        raise ExceptionGroup("unhandled errors in a TaskGroup", [ConnectionError("refused")])

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _boom)
    (row,), _ = agent_check.check_mcp_servers()
    assert "ConnectionError: refused" in row["errors"][0]
    assert "TaskGroup" not in row["errors"][0]


def test_report_has_a_row_for_every_verdict(agent_check):
    base = {
        "status": "SUCCEEDED",
        "success": 1,
        "duration_seconds": 1.0,
        "tool_calls": 0,
        "errors": [],
        "notes": [],
        "answer": "",
    }
    results = [
        {**base, "mission": "m", "case": "a", "verdict": "PASS"},
        {**base, "mission": "m", "case": "lark_ping", "verdict": "LIMIT"},
        {**base, "mission": "mcp", "case": "mcp_lark", "verdict": "FAIL"},
    ]
    report = agent_check.build_report(results, "model")
    for case in ("| a |", "| lark_ping |", "| mcp_lark |"):
        assert case in report
    assert "1 PASS, 1 LIMIT, 1 FAIL of 3 case(s)" in report


def test_artifact_failure_warns_and_keeps_session_run(agent_check, monkeypatch, tmp_path, capsys):
    """An artifact-store failure must not leave the parent FAILED with no children."""
    import mlflow

    previous_uri = mlflow.get_tracking_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    def broken_log_text(*_a, **_k):
        raise RuntimeError("Unable to locate credentials")

    monkeypatch.setattr(mlflow, "log_text", broken_log_text)
    base = {
        "mission": "m", "status": "SUCCEEDED", "verdict": "PASS", "success": 1,
        "duration_seconds": 1.0, "tool_calls": 0, "errors": [], "notes": [], "answer": "",
    }
    results = [{**base, "case": "a"}, {**base, "case": "b"}]
    try:
        session_id = agent_check._start_session_run(uri, "agent-check-test", "agent-check-t")
        with mlflow.start_run(run_name="execution-x", nested=True) as execution:
            pass  # stands in for the case's nested execution run
        parent_id = agent_check.log_to_mlflow(
            results, uri, "model", experiment="agent-check-test", parent_run_id=session_id
        )
        client = mlflow.MlflowClient(uri)
        children = client.search_runs(
            [client.get_run(parent_id).info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        )
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(previous_uri)
    assert parent_id == session_id
    assert client.get_run(parent_id).info.status == "FINISHED"
    assert {r.info.run_name for r in children} == {"a", "b", "execution-x"}
    assert execution.info.run_id in {r.info.run_id for r in children}
    assert "WARNING: could not upload MLflow artifact report.md" in capsys.readouterr().out
