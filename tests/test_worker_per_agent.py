"""Worker-per-agent split (tách worker theo agent — chỉ agent_lark_me).

Covers the three code parts of the narrowed plan B:
1. queue routing by mission (``queue_for_mission`` / dispatch_*),
2. the MCP gate in the deep-agent node (missions that never use MCP
   never call ``load_mcp_tools``),
3. per-mission lazy harness load (``load_mission_harness``) — no
   allowlist: a worker only loads its own mission's harness, so other
   missions' harness errors never flood its log.

Compose + docs are deliberately NOT covered here (separate work).
Tests are local-only — tran's rule: test files are not pushed.
"""

from __future__ import annotations

import pytest

from app.services import execution_service
from runtime.harness.registry import (
    _get_index,
    load_mission_harness,
    reset_harness_cache_for_tests,
    reset_mission_harness_cache_for_tests,
)
from runtime.mission_graph import run_mission
from runtime.tools import mcp_adapter
from seeds import load_missions

# --- 1. Queue routing ------------------------------------------------


def test_queue_for_mission_lark():
    assert execution_service.queue_for_mission("agent_lark_me_mission") == "lark"


def test_queue_for_mission_other_missions_use_default():
    assert execution_service.queue_for_mission("hotel_reception") == "celery"
    assert execution_service.queue_for_mission("agent_analytis_mission") == "celery"
    assert execution_service.queue_for_mission("unknown_mission") == "celery"


def test_queue_for_mission_none_or_empty_is_default():
    assert execution_service.queue_for_mission(None) == "celery"
    assert execution_service.queue_for_mission("") == "celery"


class _FakeTask:
    """Stand-in for the Celery task: records apply_async calls."""

    def __init__(self):
        self.calls: list[dict] = []

    def apply_async(self, args=None, kwargs=None, queue=None):
        self.calls.append({"args": args, "kwargs": kwargs, "queue": queue})
        return None


@pytest.fixture
def _fake_run_execution(monkeypatch):
    fake = _FakeTask()
    monkeypatch.setattr("app.worker.tasks.run_execution", fake)
    return fake


def test_dispatch_execution_routes_lark_to_lark_queue(_fake_run_execution):
    execution_service.dispatch_execution("exec_1", "agent_lark_me_mission")
    assert _fake_run_execution.calls == [
        {"args": ["exec_1"], "kwargs": None, "queue": "lark"}
    ]


def test_dispatch_execution_defaults_to_celery(_fake_run_execution):
    execution_service.dispatch_execution("exec_1", "hotel_reception")
    execution_service.dispatch_execution("exec_2")
    execution_service.dispatch_execution("exec_3", None)
    assert [c["queue"] for c in _fake_run_execution.calls] == [
        "celery",
        "celery",
        "celery",
    ]
    assert [c["args"] for c in _fake_run_execution.calls] == [
        ["exec_1"],
        ["exec_2"],
        ["exec_3"],
    ]


def test_dispatch_resume_routes_lark_to_lark_queue(_fake_run_execution):
    execution_service.dispatch_resume("exec_1", "approve", "agent_lark_me_mission")
    execution_service.dispatch_resume("exec_2", "reject", "hotel_reception")
    assert _fake_run_execution.calls == [
        {
            "args": ["exec_1"],
            "kwargs": {"resume_decision": "approve"},
            "queue": "lark",
        },
        {
            "args": ["exec_2"],
            "kwargs": {"resume_decision": "reject"},
            "queue": "celery",
        },
    ]


def test_create_execution_dispatches_with_mission_id(db_session, monkeypatch):
    failures = load_missions.main(
        agent="agent_lark_me", mission="agent_lark_me_mission"
    )
    assert failures == []
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        execution_service,
        "dispatch_execution",
        lambda execution_id, mission_id=None: calls.append(
            (execution_id, mission_id)
        ),
    )
    execution, problems = execution_service.create_execution(
        db_session,
        "agent_lark_me_mission",
        {"message": "ping", "chat_id": "oc_x"},
    )
    assert problems == []
    assert execution is not None
    assert calls == [(execution.id, "agent_lark_me_mission")]


# --- 2. MCP gate ------------------------------------------------------


@pytest.fixture
def _hotel_mcp_map(monkeypatch):
    """HOTEL_MCP_TOOL_CAPABILITIES mapping one tool to hotel_reception."""
    monkeypatch.setattr(
        mcp_adapter.settings,
        "hotel_mcp_tool_capabilities",
        '{"get_booking": "hotel_reception"}',
    )


def test_mission_uses_mcp_tools(_hotel_mcp_map):
    assert mcp_adapter.mission_uses_mcp_tools(["hotel_reception"]) is True
    assert mcp_adapter.mission_uses_mcp_tools(["lark_messaging"]) is False
    assert (
        mcp_adapter.mission_uses_mcp_tools(["hotel_reception", "lark_messaging"])
        is True
    )
    assert mcp_adapter.mission_uses_mcp_tools([]) is False
    assert mcp_adapter.mission_uses_mcp_tools(None) is False


def test_mission_uses_mcp_tools_empty_map(monkeypatch):
    monkeypatch.setattr(mcp_adapter.settings, "hotel_mcp_tool_capabilities", "")
    assert mcp_adapter.mission_uses_mcp_tools(["hotel_reception"]) is False


def _stubbed_agent(monkeypatch):
    """Fake build/run so run_mission reaches the deep-agent node with
    no LLM and no real tools."""
    from runtime import deep_agent as deep_agent_module

    def fake_build(*args, **kwargs):
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None, **kwargs):
        return {
            "summary": "done",
            "evidence": [
                {
                    "source": "deep_agent",
                    "kind": "summary",
                    "summary": "done",
                    "stub": False,
                }
            ],
            "actions_taken": [],
            "errors": [],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)
    # Force the free-form branch: the flow branch would compile flow
    # agents instead of calling the stubbed runner.
    monkeypatch.setattr(
        "runtime.subgraph.flow.use_flow_subgraph", lambda *a, **k: False
    )


LARK_MISSION = {
    "mission_id": "agent_lark_me_mission",
    "agent_id": "agent_lark_me",
    "objective": "Reply in a Lark chat.",
    "capabilities": ["lark_messaging"],
    "execution": {
        "mode": "autonomous",
        "agent_id": "agent_lark_me",
        "skills": ["agent-lark", "session-memory"],
        "sandbox": False,
    },
    "input_schema": {
        "type": "object",
        "required": ["message", "chat_id"],
    },
    "output_schema": {
        "type": "object",
        "properties": {"answer": {}, "actions_taken": {}},
    },
}

HOTEL_MISSION = {
    "mission_id": "hotel_reception",
    "agent_id": "hotel_receptionist",
    "objective": "Answer a hotel guest.",
    "capabilities": ["hotel_reception"],
    "execution": {"mode": "autonomous", "agent_id": "hotel_receptionist"},
    "input_schema": {"type": "object"},
    "output_schema": {"type": "object", "properties": {"answer": {}}},
}


def _run_with_mcp_recording(monkeypatch, mission, input_data, exec_id):
    _stubbed_agent(monkeypatch)
    calls: list[bool] = []

    # Phase B (local test update): the async deep-agent node loads MCP
    # tools via load_mcp_tools_async, not the sync load_mcp_tools.
    async def _fake_load(capabilities=None):  # noqa: ARG001
        calls.append(True)
        return []

    monkeypatch.setattr(mcp_adapter, "load_mcp_tools_async", _fake_load)
    final = run_mission(dict(mission), dict(input_data), exec_id)
    return final, calls


def test_lark_run_never_calls_load_mcp_tools(monkeypatch, _hotel_mcp_map):
    final, calls = _run_with_mcp_recording(
        monkeypatch,
        LARK_MISSION,
        {"message": "ping", "chat_id": "oc_x"},
        "exec_gate_lark",
    )
    assert calls == [], f"lark run called load_mcp_tools; errors: {final.get('errors')}"
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"


def test_hotel_run_calls_load_mcp_tools(monkeypatch, _hotel_mcp_map):
    final, calls = _run_with_mcp_recording(
        monkeypatch, HOTEL_MISSION, {}, "exec_gate_hotel"
    )
    assert calls == [True], f"errors: {final.get('errors')}"
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"


# --- 3. Per-mission lazy harness load (no allowlist) -----------------
# Step 4 of plan B removed HARNESS_MISSION_ALLOWLIST: the worker no
# longer fetches the whole index and filters it — each run loads only
# its own mission's harness via load_mission_harness(mission_id).


@pytest.fixture
def _harness_db_mode(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "harness_source", "db")
    reset_harness_cache_for_tests()
    reset_mission_harness_cache_for_tests()
    yield
    reset_harness_cache_for_tests()
    reset_mission_harness_cache_for_tests()


def _seed_two_missions(db_session):
    from app.services.mission_service import upsert_mission

    for name in ("hotel_reception", "agent_lark_me_mission"):
        row = load_missions.load_mission_file(
            load_missions.BASE / "missions" / f"{name}.yaml"
        )
        upsert_mission(db_session, row)


def test_harness_mission_allowlist_setting_removed():
    from app.config import settings

    assert not hasattr(settings, "harness_mission_allowlist")


def test_full_index_loads_all_missions(db_session, _harness_db_mode):
    # No filtering any more: the whole index is built unfiltered
    # (it only serves admin lookups + GET /health now).
    _seed_two_missions(db_session)
    index = _get_index(force=True)
    assert {"hotel_reception", "agent_lark_me_mission"} <= set(index.by_mission)


def test_load_mission_harness_returns_each_missions_own_harness(db_session, _harness_db_mode):
    # Per-mission lazy load: lark gets the lark harness (flow on,
    # lark failure notice on, not user-runnable), hotel gets the hotel
    # harness (user-runnable, exposes public chat) — each load reads
    # only that mission's row, never the other mission's harness.
    _seed_two_missions(db_session)
    lark = load_mission_harness("agent_lark_me_mission")
    assert lark.flow_subgraph.enabled is True
    assert lark.notifications.lark_failure_notice is True
    assert lark.security.user_runnable is False
    hotel = load_mission_harness("hotel_reception")
    assert hotel.security.user_runnable is True
    assert hotel.guest_channel.exposes_public_chat is True
    assert hotel.builtin_tools.deny is True


def test_load_mission_harness_seed_mode_loads_only_that_mission(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "harness_source", "seed")
    reset_mission_harness_cache_for_tests()
    try:
        lark = load_mission_harness("agent_lark_me_mission")
        assert lark.flow_subgraph.enabled is True
        assert lark.notifications.lark_failure_notice is True
    finally:
        reset_mission_harness_cache_for_tests()
