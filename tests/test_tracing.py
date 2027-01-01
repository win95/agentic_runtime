"""Session-tracing tests — LangSmith metadata/tags + MLflow run tags.

No LLM, no live services: the LangSmith side is asserted on the
``RunnableConfig`` the graph/agent invoke actually receives, and the
MLflow side is asserted against a fake ``mlflow`` module (the real
client is never contacted).
"""

import contextlib
import sys
import types

import pytest

import runtime.tracing as tracing_module
from runtime.tracing import (
    mlflow_execution_run,
    mlflow_router_trace,
    set_router_trace_result,
)

# --- Builders ---


# --- MLflow execution run ---


class _FakeActiveRun:
    """Minimal stand-in for mlflow's ActiveRun context manager."""

    def __init__(self, calls):
        self._calls = calls

    def __enter__(self):
        self._calls.append(("enter",))
        return self

    def __exit__(self, *exc):
        self._calls.append(("exit",))
        return False


def _install_fake_mlflow(monkeypatch, calls, start_raises=False):
    fake = types.ModuleType("mlflow")

    def _start_run(*, run_name, nested):
        calls.append(("start_run", run_name, nested))
        if start_raises:
            raise RuntimeError("tracking server down")
        return _FakeActiveRun(calls)

    def _set_tag(key, value):
        calls.append(("set_tag", key, value))

    fake.start_run = _start_run
    fake.set_tag = _set_tag
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(tracing_module, "is_mlflow_tracing_enabled", lambda: True)
    return fake


def test_mlflow_execution_run_disabled_yields_none(monkeypatch):
    monkeypatch.setattr(tracing_module, "is_mlflow_tracing_enabled", lambda: False)
    with mlflow_execution_run("exec-1", "fault_analysis", None, "sess-1") as run:
        assert run is None


def test_mlflow_execution_run_tags_and_closes(monkeypatch):
    calls: list = []
    _install_fake_mlflow(monkeypatch, calls)
    seen = []
    with mlflow_execution_run(
        "exec-1", "fault_analysis", "fault_investigator", "sess-abc"
    ) as run:
        assert run is not None
        seen.append("body")
    assert seen == ["body"]
    assert ("start_run", "execution-exec-1", True) in calls
    assert ("set_tag", "execution_id", "exec-1") in calls
    assert ("set_tag", "mission_id", "fault_analysis") in calls
    assert ("set_tag", "agent_id", "fault_investigator") in calls
    assert ("set_tag", "session_id", "sess-abc") in calls
    assert ("enter",) in calls
    assert ("exit",) in calls
    # The run is closed even though the body succeeded.
    assert calls.index(("exit",)) > calls.index(("enter",))


def test_mlflow_execution_run_start_failure_is_best_effort(monkeypatch):
    calls: list = []
    _install_fake_mlflow(monkeypatch, calls, start_raises=True)
    ran = []
    with mlflow_execution_run("exec-1", "fault_analysis") as run:
        assert run is None
        ran.append(True)
    assert ran == [True]
    assert ("start_run", "execution-exec-1", True) in calls


def test_mlflow_execution_run_does_not_swallow_body_errors(monkeypatch):
    calls: list = []
    _install_fake_mlflow(monkeypatch, calls)
    with pytest.raises(ValueError, match="boom"):
        with mlflow_execution_run("exec-1", "fault_analysis"):
            raise ValueError("boom")
    # The run is still closed on the way out.
    assert ("exit",) in calls


# --- MLflow router trace (round 2 #9) ---


class _FakeLiveSpan:
    """Minimal stand-in for mlflow's LiveSpan context manager."""

    def __init__(self, calls, name, attributes):
        self._calls = calls
        self.name = name
        self.attributes = dict(attributes or {})

    def __enter__(self):
        self._calls.append(("span_enter", self.name))
        return self

    def __exit__(self, *exc):
        self._calls.append(("span_exit", self.name))
        return False

    def set_attribute(self, key, value):
        self.attributes[key] = value
        self._calls.append(("span_attr", key, value))


def _install_fake_mlflow_for_router(monkeypatch, calls):
    fake = types.ModuleType("mlflow")

    def _start_span(*, name, attributes=None):
        calls.append(("start_span", name, dict(attributes or {})))
        return _FakeLiveSpan(calls, name, attributes)

    def _update_current_trace(*, session_id=None, tags=None):
        calls.append(
            ("update_current_trace", session_id, dict(tags or {}))
        )

    fake.start_span = _start_span
    fake.update_current_trace = _update_current_trace
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(tracing_module, "is_mlflow_tracing_enabled", lambda: True)
    return fake


def test_mlflow_router_trace_disabled_yields_none(monkeypatch):
    monkeypatch.setattr(tracing_module, "is_mlflow_tracing_enabled", lambda: False)
    with mlflow_router_trace("sess-1", "agent_lark_me_mission") as span:
        assert span is None


def test_mlflow_router_trace_attaches_session_to_trace(monkeypatch):
    """#9: the trace itself carries the session (mlflow.trace.session
    via update_current_trace), not just the model-call span — and a
    fast_answer turn (no model call) still gets a trace."""
    calls: list = []
    _install_fake_mlflow_for_router(monkeypatch, calls)
    with mlflow_router_trace("sess-abc", "agent_lark_me_mission") as span:
        assert span is not None
        set_router_trace_result(
            span, decision="fast_answer", flow_id=None, execution_id=None
        )
    assert ("start_span", "router.route", {
        "component": "router",
        "mission_id": "agent_lark_me_mission",
        "session_id": "sess-abc",
    }) in calls
    assert ("update_current_trace", "sess-abc", {"mission_id": "agent_lark_me_mission"}) in calls
    assert ("update_current_trace", None, {"decision": "fast_answer"}) in calls
    assert ("span_attr", "decision", "fast_answer") in calls
    assert ("span_enter", "router.route") in calls
    assert ("span_exit", "router.route") in calls
    assert calls.index(("span_exit", "router.route")) > calls.index(
        ("span_enter", "router.route")
    )


def test_mlflow_router_trace_result_is_best_effort(monkeypatch):
    """A dead span / missing tracing never breaks the route."""
    set_router_trace_result(None, decision="execute")
    calls: list = []
    _install_fake_mlflow_for_router(monkeypatch, calls)
    with mlflow_router_trace("sess-1", "m1") as span:
        assert span is not None
    # No decision recorded — the span still closed cleanly.
    assert ("span_exit", "router.route") in calls


def test_mlflow_router_trace_start_failure_yields_none(monkeypatch):
    fake = types.ModuleType("mlflow")

    def _start_span(*, name, attributes=None):
        raise RuntimeError("tracking server down")

    fake.start_span = _start_span
    fake.update_current_trace = lambda **kw: None
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(tracing_module, "is_mlflow_tracing_enabled", lambda: True)
    with mlflow_router_trace("sess-1", "m1") as span:
        assert span is None


# --- LangSmith config on the graph invoke ---


@contextlib.contextmanager
def _no_checkpointer():
    yield None


# --- LangSmith config on the Deep Agent invoke ---


