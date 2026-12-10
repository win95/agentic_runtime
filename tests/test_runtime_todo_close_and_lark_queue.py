"""write_todos passes the layer gate (todos can close) + agent-based Lark queue routing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import execution_service
from app.services import mission_runtime_service as service
from runtime.hooks import builtin
from runtime.hooks.events import HookContext

SETUP = ["Gọi tool A và ghi kết quả", "Gọi tool B và ghi kết quả", "Tổng hợp"]


# --- Bug 1: write_todos vs enforce_layer ------------------------------------


def _ctx(tool_name: str, **kw) -> HookContext:
    return HookContext(
        execution_id="exec_t",
        mission_id="rt_trial",
        tool_name=tool_name,
        tool_input={"todos": [{"content": SETUP[0], "status": "completed"}]},
        capabilities=kw.get("capabilities", ["lark_calendar"]),
        allowed_tools=kw.get("allowed_tools", ["lark_calendar_freebusy"]),
    )


def test_planning_tool_names_come_from_todo_middleware():
    from langchain.agents.middleware import TodoListMiddleware

    expected = {t.name for t in TodoListMiddleware().tools}
    assert "write_todos" in expected
    assert builtin._planning_tool_names() == frozenset(expected)


def test_enforce_layer_allows_write_todos_with_capabilities_and_pins():
    assert builtin.enforce_layer(_ctx("write_todos")) is None


def test_enforce_layer_still_denies_unknown_tools():
    decision = builtin.enforce_layer(_ctx("not_a_registered_tool"))
    assert decision is not None and decision.action == "deny"


def test_write_todos_is_not_a_builtin_file_tool():
    # deny_builtin_tools shares _BUILTIN_FILE_TOOLS: a mission denying
    # file tools must not lose its todo tool, and vice versa.
    assert "write_todos" not in builtin._BUILTIN_FILE_TOOLS


def test_planning_tool_names_fail_closed(monkeypatch):
    import langchain.agents.middleware as mw

    builtin._planning_tool_names.cache_clear()
    monkeypatch.delattr(mw, "TodoListMiddleware")
    try:
        assert builtin._planning_tool_names() == frozenset()
        decision = builtin.enforce_layer(_ctx("write_todos"))
        assert decision is not None and decision.action == "deny"
    finally:
        monkeypatch.undo()
        builtin._planning_tool_names.cache_clear()


def _runtime(db):
    row = service.ensure_runtime(
        db,
        mission_id="rt_trial",
        session_id="rt-trial-test",
        source="mode",
        setup_todos=list(SETUP),
    )
    service.activate_runtime(db, row.id)
    db.refresh(row)
    return row


def test_agent_reported_completion_closes_only_that_runtime_todo(db_session):
    row = _runtime(db_session)
    summary = service.sync_todos_from_agent(
        db_session,
        row,
        [
            {"content": SETUP[0], "status": "completed"},
            {"content": SETUP[1], "status": "pending"},
            {"content": SETUP[2], "status": "pending"},
        ],
    )
    statuses = {t.content: t.status for t in service.list_todos(db_session, row.id)}
    assert statuses[SETUP[0]] == "completed"
    assert statuses[SETUP[1]] == "pending"
    assert statuses[SETUP[2]] == "pending"
    assert summary["pending_approval"] == []


def test_round_without_agent_completion_leaves_todo_open(db_session):
    row = _runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "pending"} for c in SETUP]
    )
    assert len(service.list_open_todos(db_session, row.id)) == 3


def test_cycle_completes_early_once_agent_closed_every_todo(db_session):
    row = _runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "completed"} for c in SETUP]
    )
    first = service.list_todos(db_session, row.id)[0]
    execution = SimpleNamespace(
        input={"mode": "active_round", "target_todo_id": first.id, "mission_runtime_id": row.id},
        mission_runtime_id=row.id,
    )
    outcome = service.chain_after_round(db_session, execution, "SUCCEEDED")
    assert outcome["action"] == "cycle_complete"
    assert outcome.get("ended") != "cycle_todo_limit"
    db_session.refresh(row)
    assert row.cycles_completed == 1
    assert row.cycle_rest_until is not None


# --- Bug 2: queue routing by the mission's agent -------------------------------


def test_queue_routes_any_agent_lark_me_mission_to_lark():
    assert execution_service.queue_for_mission("rt_trial_tasks_check", "agent_lark_me") == "lark"
    assert execution_service.queue_for_mission("missions_runtime_mission", "agent_lark_me") == "lark"


def test_queue_mission_override_and_defaults_unchanged():
    assert execution_service.queue_for_mission("agent_lark_me_mission") == "lark"
    assert execution_service.queue_for_mission("agent_lark_me_mission", None) == "lark"
    assert execution_service.queue_for_mission("hotel_reception", "agent_hotel") == "celery"
    assert execution_service.queue_for_mission("x", None) == "celery"
    assert execution_service.queue_for_mission(None, None) == "celery"


class _FakeTask:
    def __init__(self):
        self.calls: list[dict] = []

    def apply_async(self, args=None, kwargs=None, queue=None):
        self.calls.append({"args": args, "kwargs": kwargs, "queue": queue})


@pytest.fixture
def fake_run_execution(monkeypatch):
    fake = _FakeTask()
    monkeypatch.setattr("app.worker.tasks.run_execution", fake)
    return fake


def test_dispatch_uses_agent_for_queue(fake_run_execution):
    execution_service.dispatch_execution("exec_1", "rt_trial_base_check", agent_id="agent_lark_me")
    execution_service.dispatch_execution("exec_2", "rt_trial_base_check")
    execution_service.dispatch_resume("exec_3", "approve", "rt_trial_base_check", agent_id="agent_lark_me")
    assert [c["queue"] for c in fake_run_execution.calls] == ["lark", "celery", "lark"]


def test_create_execution_dispatches_with_mission_agent(db_session, monkeypatch):
    from app.models.mission import Mission

    db_session.add(
        Mission(
            id="rt_trial_tasks_check",
            name="t",
            version=1,
            objective="",
            input_schema={"type": "object"},
            output_schema={},
            execution_config={},
            capabilities=[],
            agent_id="agent_lark_me",
        )
    )
    db_session.commit()
    seen: list[tuple] = []
    monkeypatch.setattr(
        execution_service,
        "dispatch_execution",
        lambda eid, mission_id=None, agent_id=None: seen.append((mission_id, agent_id)),
    )
    execution, problems = execution_service.create_execution(
        db_session, "rt_trial_tasks_check", {"mode": "active_round"}
    )
    assert problems == [] and execution is not None
    assert seen == [("rt_trial_tasks_check", "agent_lark_me")]


# --- Round label echo: "#<id> — <content>" written back by the agent ---------


def test_round_message_uses_the_shared_label():
    from runtime.mission_runtime import build_round_input, round_todo_label

    data = build_round_input(
        {"id": "rt1", "mission_id": "m", "session_id": "s", "thread_id": "s:m", "source": "mode"},
        target_todo={"id": 71, "content": SETUP[0]},
    )
    assert round_todo_label(71, SETUP[0]) in data["message"]


def test_agent_echo_of_round_label_closes_the_runtime_todo(db_session):
    from runtime.mission_runtime import round_todo_label

    row = _runtime(db_session)
    first = service.list_todos(db_session, row.id)[0]
    summary = service.sync_todos_from_agent(
        db_session,
        row,
        [{"content": round_todo_label(first.id, first.content), "status": "completed"}],
    )
    todos = service.list_todos(db_session, row.id)
    assert {t.content: t.status for t in todos}[first.content] == "completed"
    assert summary["pending_approval"] == []
    assert len(todos) == len(SETUP)  # no new "outside setup list" row


def test_only_the_round_label_is_stripped():
    out = service._resolve_round_labels(
        [
            {"content": "#12 — Gọi tool A", "status": "completed"},
            {"content": "#hashtag là nội dung thật", "status": "pending"},
            {"content": "Bước #3 — giữ nguyên", "status": "pending"},
        ],
        rows=[],
    )
    assert [t["content"] for t in out] == [
        "Gọi tool A",
        "#hashtag là nội dung thật",
        "Bước #3 — giữ nguyên",
    ]


def test_label_survives_agent_outcome_normalization(db_session):
    """Regression (trial4): deep_agent normalizes the agent's todos before
    the sync; the id label must survive that so the sync can match by id
    even when the echoed text differs (e.g. a trailing period)."""
    from runtime.mission_runtime import normalize_agent_todos, round_todo_label

    row = _runtime(db_session)
    first = service.list_todos(db_session, row.id)[0]
    outcome = normalize_agent_todos(
        [{"content": round_todo_label(first.id, first.content) + ".", "status": "completed"}]
    )
    assert outcome[0]["content"].startswith(f"#{first.id} — ")
    summary = service.sync_todos_from_agent(db_session, row, outcome)
    todos = service.list_todos(db_session, row.id)
    assert {t.id: t.status for t in todos}[first.id] == "completed"
    assert summary["pending_approval"] == [] and len(todos) == len(SETUP)


def test_labelled_paraphrase_closes_the_row_named_by_id(db_session):
    row = _runtime(db_session)
    second = service.list_todos(db_session, row.id)[1]
    summary = service.sync_todos_from_agent(
        db_session,
        row,
        [{"content": f"#{second.id} — tool B (đã gọi, viết lại khác chữ)", "status": "completed"}],
    )
    todos = service.list_todos(db_session, row.id)
    assert {t.id: t.status for t in todos}[second.id] == "completed"
    assert summary["pending_approval"] == [] and len(todos) == len(SETUP)


def test_label_id_of_another_runtime_is_not_trusted(db_session):
    row = _runtime(db_session)
    summary = service.sync_todos_from_agent(
        db_session, row, [{"content": "#999999 — việc lạ", "status": "completed"}]
    )
    assert all(t.status == "pending" for t in service.list_todos(db_session, row.id)
               if t.origin == "setup")
    assert len(summary["pending_approval"]) == 1  # unknown -> F11 gate, as before


def test_round_message_asks_for_write_todos_on_target():
    from runtime.mission_runtime import build_round_input

    data = build_round_input(
        {"id": "rt1", "mission_id": "m", "session_id": "s", "thread_id": "s:m", "source": "mode"},
        target_todo={"id": 7, "content": SETUP[0]},
    )
    assert "write_todos" in data["message"] and "#7 — " in data["message"]


def test_round_message_fits_input_gate_for_long_todo():
    """Regression (trial5): a long target todo pushed the round message past
    the 500-char input cap and the chain stopped with round_failed."""
    from runtime.mission_runtime import build_round_input
    from runtime.security import MAX_STRING_FIELD_CHARS

    long_content = "Gọi lark_search_base_records " + "x" * 600
    data = build_round_input(
        {"id": "rt1", "mission_id": "m", "session_id": "s", "thread_id": "s:m", "source": "mode"},
        target_todo={"id": 99, "content": long_content},
    )
    assert len(data["message"]) <= MAX_STRING_FIELD_CHARS
    assert "#99 — Gọi lark_search_base_records" in data["message"]
    assert data["message"].endswith("status completed.")
    assert "theo thứ tự" not in data["message"]  # no whole-list instruction
