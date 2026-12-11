"""Mission runtime — pha 3 (2026-12-08): bảng DB MissionRuntime/todo +
write_plan + TodoListMiddleware + todo block cho worker + F11
human-in-the-loop phê duyệt thêm việc (vòng kín) + gate F6 ở đường
card action.

Local only (NOT pushed, per the no-test-push rule). No DB Postgres,
no live model, no Lark thật: SQLite in-memory (conftest), fake
sender/card, fake model cho middleware — cùng stubs với
tests/test_mission_runtime_phase1.py / phase2.

Lưu ý: file tests/test_alembic_migrations.py cũ đã XÓA ở pha này —
remote đã xóa nó trong PR #21 (0018 drop RAG tables làm assertion
ontology_entities của nó sai), và 0018 dùng DROP TABLE ... CASCADE
(Postgres-only, SQLite không chạy được). Kiểm tra migration sống ở
cuối file này: single head 0019, upgrade/downgrade 0019 trên SQLite
qua stamp 0018, offline --sql.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sqlite3
import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage

from app.models.mission_runtime import (
    TODO_STATUS_COMPLETED,
    TODO_STATUS_PENDING,
    TODO_STATUS_PENDING_APPROVAL,
)
from runtime.mission_runtime import (
    MissionRuntime,
    merge_todos,
    normalize_agent_todos,
    render_todo_block,
)
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.write_plan import build_todo_skeleton, write_plan_node

MISSION_ID = "agent_lark_me_mission"
SESSION_ID = "lark-abc123"

SETUP = [
    "Đọc yêu cầu trong chat",
    "Xác định việc cần làm",
    "Thực hiện việc đã xác định",
    "Kiểm tra kết quả trước khi trả lời",
    "Trả lời user trong đúng thread/chat",
]


def _mission_dict():
    return {
        "mission_id": MISSION_ID,
        "name": "Lark",
        "version": 1,
        "objective": "Bot Lark",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "chat_id": {"type": "string"},
            },
            "anyOf": [{"required": ["message", "chat_id"]}, {"required": ["mode"]}],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "actions_taken": {"type": "array"},
                "files": {"type": "array"},
            },
        },
        "execution": {
            "mode": "autonomous",
            "agent_id": "agent_lark_me",
            "setup_todos": list(SETUP),
        },
        "capabilities": ["lark_messaging"],
        "agent_id": "agent_lark_me",
    }


class FakeRedis:
    """Minimal in-memory Redis (same stub as phase 1/2 tests)."""

    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.keys: dict[str, str] = {}

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def lrange(self, key, start, end):
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def llen(self, key):
        return len(self.lists.get(key, []))

    def expire(self, key, ttl):
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if key in self.lists:
                del self.lists[key]
                removed += 1
            if key in self.keys:
                del self.keys[key]
                removed += 1
        return removed

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    def exists(self, *keys):
        return sum(1 for key in keys if key in self.keys)

    def get(self, key):
        return self.keys.get(key)


def _runtime(db, setup=None):
    from app.services import mission_runtime_service as service

    return service.ensure_runtime(
        db,
        mission_id=MISSION_ID,
        session_id=SESSION_ID,
        source="mode",
        setup_todos=list(setup if setup is not None else SETUP),
    )


# --- write_plan: skeleton rules-only ------------------------------------


def test_build_todo_skeleton_setup_first_flow_step_closing():
    skeleton = build_todo_skeleton(
        mission=_mission_dict(),
        catalog={"flows": [{"id": "task-query", "goal": "Trả lời hỏi về task"}]},
        flow_id="task-query",
        intent="xem task quá hạn",
        setup_todos=list(SETUP),
    )
    assert skeleton[: len(SETUP)] == SETUP  # setup list đứng đầu, giữ thứ tự
    assert any("task-query" in s for s in skeleton)
    # Setup đã chứa sẵn 2 bước đóng (verify + reply) nên chúng bị dedup,
    # không append lại: skeleton = setup + intent + flow = 7 bước.
    assert skeleton[-2:] == [
        "Hiểu yêu cầu: xem task quá hạn",
        "Thực hiện flow 'task-query': Trả lời hỏi về task",
    ]
    assert 3 <= len(skeleton) <= 7
    assert len(skeleton) == len(set(skeleton))  # không trùng


def test_build_todo_skeleton_pads_to_three_and_caps_at_seven():
    bare = build_todo_skeleton(mission={}, catalog={}, setup_todos=[])
    assert len(bare) == 3
    many = build_todo_skeleton(
        mission={},
        catalog={},
        setup_todos=[f"Bước setup {i}" for i in range(10)],
    )
    assert len(many) == 7
    assert many[-2:] == [
        "Kiểm tra kết quả trước khi trả lời",
        "Trả lời user trong đúng thread/chat",
    ]


def test_build_todo_skeleton_is_deterministic():
    kwargs = dict(
        mission=_mission_dict(),
        catalog={"flows": [{"id": "file", "goal": "Tạo file"}]},
        flow_id="file",
        intent="xuất báo cáo",
        setup_todos=list(SETUP),
    )
    assert build_todo_skeleton(**kwargs) == build_todo_skeleton(**kwargs)


# --- write_plan node: persist runtime + skeleton ------------------------


def test_write_plan_node_persists_runtime_and_todos(db_session):
    from app.services import mission_runtime_service as service

    state = {
        "mission_resolved": True,
        "mission_source": "mode",
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "mission": _mission_dict(),
        "catalog": {"flows": [{"id": "task-query", "goal": "Trả lời hỏi về task"}]},
        "flow_id": "task-query",
        "intent": "xem task quá hạn",
        "mode": "remind_tasks",
    }
    deps = RouterDeps(db=db_session, redis_client=FakeRedis())
    out = write_plan_node(state, deps)
    assert out["mission_runtime_id"]
    assert 3 <= len(out["todos"]) <= 7
    assert out["write_plan"]["skeleton"][0] == SETUP[0]
    # DB: đúng mission/mode, todo skeleton đã ghi.
    row, open_todos = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert row is not None and row.id == out["mission_runtime_id"]
    assert row.thread_id == f"{SESSION_ID}:{MISSION_ID}"
    assert row.setup_todos == SETUP
    assert [t["content"] for t in open_todos] == [t["content"] for t in out["todos"]]
    # Gọi lại: idempotent — không nhân đôi todo.
    out2 = write_plan_node(state, deps)
    assert out2["mission_runtime_id"] == out["mission_runtime_id"]
    _, open2 = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert len(open2) == len(open_todos)


def test_write_plan_node_without_db_is_noop():
    state = {
        "mission_resolved": True,
        "mission_source": "mode",
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "mission": _mission_dict(),
        "catalog": {},
    }
    assert write_plan_node(state, RouterDeps(db=None, redis_client=FakeRedis())) == {}
    assert write_plan_node({**state, "mission_resolved": False}, RouterDeps(db=None)) == {}


def test_write_plan_runs_in_router_graph(monkeypatch, db_session):
    """Đi qua graph thật: resolve_mission -> write_plan -> execute."""
    from langchain_core.messages import AIMessage as _AIMessage

    from runtime.router import RouterDeps as _Deps

    calls: list = []

    def invoker(messages, tool_spec, timeout):
        calls.append((tool_spec or {}).get("function", {}).get("name"))
        return _AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_decision",
                    "args": {
                        "flow_id": None,
                        "skill": None,
                        "intent": "nhắc task",
                        "missing_info": [],
                        "reply": "",
                        "decision": "execute",
                    },
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        )

    class _FakeExecution:
        id = "exec-1"

    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (_FakeExecution(), []),
    )
    from app.services import mission_runtime_service as service

    state = initial_state(
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=None,
        session_id=SESSION_ID,
        message_text="",
        chat_id="oc_test",
        mode="remind_tasks",
    )
    # Router config: understand cần harness router — dùng object tối thiểu.
    from runtime.harness.schema import RouterHarness

    state["router_config"] = RouterHarness(enabled=True)
    state["catalog"] = {
        "skills": [],
        "flows": [],
        "unmapped_skills": [],
        "mode_map": {"remind_tasks": "task-remind"},
        "primary_skill": None,
    }
    deps = _Deps(db=db_session, redis_client=FakeRedis(), invoke_model=invoker)
    final = asyncio.run(build_router_graph(deps).ainvoke(state))
    assert final["decision"] == "execute"
    assert final["mission_resolved"] is True
    assert final["mission_runtime_id"]
    assert 3 <= len(final.get("todos") or []) <= 7
    row, _ = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert row is not None and row.id == final["mission_runtime_id"]


# --- service: runtime row + todo list -----------------------------------


def test_service_ensure_and_open_todos(db_session):
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, ["Bước A", "Bước B"])
    assert [t["content"] for t in service.list_open_todos(db_session, runtime.id)] == [
        "Bước A",
        "Bước B",
    ]
    # completed không load lại thành việc đang làm; pending_approval
    # và rejected cũng không nằm trong active list.
    rows = service.list_todos(db_session, runtime.id)
    rows[0].status = TODO_STATUS_COMPLETED
    db_session.commit()
    assert [t["content"] for t in service.list_open_todos(db_session, runtime.id)] == ["Bước B"]
    # from_db_row hydrate đúng id/todos.
    hydrated = MissionRuntime.from_db_row(runtime, service.list_open_todos(db_session, runtime.id))
    assert hydrated.mission_id == MISSION_ID and hydrated.thread_id.endswith(MISSION_ID)
    assert [t["content"] for t in hydrated.todos] == ["Bước B"]


def test_add_todo_gate_non_setup_goes_pending_approval(db_session):
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, SETUP)
    row, added_as = service.add_todo(
        db_session, runtime, "Việc agent tự nghĩ ra", execution_id="exec-1"
    )
    assert added_as == "pending_approval"
    assert row.status == TODO_STATUS_PENDING_APPROVAL
    # Chưa duyệt thì KHÔNG có trong todo đang làm.
    assert "Việc agent tự nghĩ ra" not in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]
    # Thêm lại cùng nội dung: dedup, không tạo row thứ hai.
    row2, added_as2 = service.add_todo(db_session, runtime, "Việc agent tự nghĩ ra")
    assert row2.id == row.id and added_as2 == "existing"
    # Việc CÓ trong setup list thì vào thẳng active list.
    runtime.setup_todos = [*SETUP, "Việc setup mới"]
    db_session.commit()
    row3, added_as3 = service.add_todo(db_session, runtime, "Việc setup mới")
    assert added_as3 == "active" and row3.status == TODO_STATUS_PENDING
    assert "Việc setup mới" in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]


def test_merge_todos_dedup_keeps_priority_order():
    existing = [
        {"content": "Đọc yêu cầu trong chat", "status": "completed"},
        {"content": "Xác định việc cần làm", "status": "pending"},
    ]
    incoming = [
        {"content": "Xác định  việc cần làm", "status": "pending"},
        {"content": "Việc mới", "status": "pending"},
    ]
    merged = merge_todos(existing, incoming)
    assert [m["content"] for m in merged] == [
        "Đọc yêu cầu trong chat",
        "Xác định việc cần làm",
        "Việc mới",
    ]


def test_render_todo_block_only_open_todos():
    block = render_todo_block(
        [
            {"content": "A", "status": "pending"},
            {"content": "B", "status": "in_progress"},
            {"content": "C", "status": "completed"},
            {"content": "D", "status": "pending_approval"},
        ]
    )
    assert "[pending] A" in block and "[in_progress] B" in block
    assert "C" not in block and "D" not in block
    assert render_todo_block([]) == ""


def test_normalize_agent_todos_coerces_bad_status():
    out = normalize_agent_todos(
        [
            {"content": "  Làm A ", "status": "pending_approval"},
            {"content": "", "status": "pending"},
            {"content": "Làm B", "status": "completed"},
            "not-a-dict",
        ]
    )
    # Agent không tự cấp quyền pending_approval cho mình.
    assert out == [
        {"content": "Làm A", "status": "pending"},
        {"content": "Làm B", "status": "completed"},
    ]


# --- sync cuối execution + F11 vòng kín -----------------------------------


def test_sync_todos_from_agent_updates_and_gates_with_card(db_session):
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, SETUP[:3])
    sent: list = []

    def fake_sender(chat_id, card_json):
        sent.append((chat_id, json.loads(card_json)))
        return {"message_id": "om_card", "chat_id": chat_id}

    summary = service.sync_todos_from_agent(
        db_session,
        runtime,
        [
            {"content": "Đọc yêu cầu trong chat", "status": "completed"},
            {"content": "Xác định việc cần làm", "status": "in_progress"},
            {"content": "Thực hiện việc đã xác định", "status": "pending"},
            {"content": "Việc ngoài setup", "status": "pending"},
        ],
        execution_id="exec-1",
        chat_id="oc_test",
        send_card=fake_sender,
    )
    assert [u["content"] for u in summary["updated"]] == [
        "Đọc yêu cầu trong chat",
        "Xác định việc cần làm",
    ]
    assert [p["content"] for p in summary["pending_approval"]] == ["Việc ngoài setup"]
    assert summary["cards_sent"] == 1
    # Card: 2 nút Đồng ý / Từ chối, value mang approval_id + chat_id.
    _, card = sent[0]
    assert sent[0][0] == "oc_test"
    buttons = card["elements"][1]["actions"]
    assert [b["text"]["content"] for b in buttons] == ["Đồng ý", "Từ chối"]
    # Lark SDK only accepts object-type values (error 200671 otherwise).
    assert isinstance(buttons[0]["value"], dict)
    approve_value = buttons[0]["value"]
    assert approve_value["action"] == "todo_approve"
    assert approve_value["chat_id"] == "oc_test"
    approval_id = approve_value["approval_id"]
    assert summary["pending_approval"][0]["id"] == approval_id
    # Việc ngoài setup CHƯA duyệt thì không có trong active list.
    assert "Việc ngoài setup" not in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]


def test_sync_todos_no_chat_no_card(db_session):
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    summary = service.sync_todos_from_agent(
        db_session,
        runtime,
        [{"content": "Việc ngoài setup", "status": "pending"}],
        execution_id="exec-1",
        chat_id=None,
    )
    assert len(summary["pending_approval"]) == 1
    assert summary["cards_sent"] == 0


def test_approval_closed_loop_approve_and_reject(db_session):
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, SETUP[:2])
    row_a, _ = service.add_todo(db_session, runtime, "Việc A ngoài setup")
    row_b, _ = service.add_todo(db_session, runtime, "Việc B ngoài setup")
    # Đồng ý A -> vào active list.
    decided, outcome = service.apply_approval(db_session, row_a.id, "approve")
    assert outcome == "approved" and decided.status == TODO_STATUS_PENDING
    assert "Việc A ngoài setup" in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]
    # Duyệt lại: đã xử lý rồi, không đổi.
    _, outcome2 = service.apply_approval(db_session, row_a.id, "approve")
    assert outcome2 == "not_pending"
    # Từ chối B -> rejected, không vào list, giữ lại để audit.
    _, outcome3 = service.apply_approval(db_session, row_b.id, "reject", note="không cần")
    assert outcome3 == "rejected"
    assert "Việc B ngoài setup" not in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]
    remaining = service.list_todos(db_session, runtime.id)
    rejected = [r for r in remaining if r.content == "Việc B ngoài setup"]
    assert len(rejected) == 1 and rejected[0].decision_note == "không cần"
    # Id lạ -> not_found.
    assert service.apply_approval(db_session, 999999, "approve") == (None, "not_found")


def test_approval_updates_sent_card_in_place(db_session):
    """Live finding 2026-12-09: the WS callback is acked empty by the
    SDK, so the card only changes when the worker PATCHes it after the
    decision. Final decisions update the card (no buttons left); a
    duplicate tap or a capped approve does not."""
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, SETUP[:2])
    row_a, _ = service.add_todo(db_session, runtime, "Việc A ngoài setup")
    row_b, _ = service.add_todo(db_session, runtime, "Việc B ngoài setup")
    row_a.card_message_id = "om_a"
    row_b.card_message_id = "om_b"
    db_session.commit()
    updates: list = []

    def fake_update(message_id, card_json):
        updates.append((message_id, json.loads(card_json)))
        return {"message_id": message_id}

    _, outcome = service.apply_approval(db_session, row_a.id, "approve", update_card=fake_update)
    assert outcome == "approved"
    _, outcome2 = service.apply_approval(db_session, row_a.id, "approve", update_card=fake_update)
    assert outcome2 == "not_pending"
    _, outcome3 = service.apply_approval(db_session, row_b.id, "reject", update_card=fake_update)
    assert outcome3 == "rejected"
    assert [m for m, _ in updates] == ["om_a", "om_b"]  # duplicate tap: no update
    approved_card, rejected_card = updates[0][1], updates[1][1]
    assert approved_card["header"]["template"] == "green"
    assert rejected_card["header"]["template"] == "grey"
    for card in (approved_card, rejected_card):
        assert all(e.get("tag") != "action" for e in card["elements"])  # buttons gone
    assert "Việc A ngoài setup" in approved_card["elements"][0]["text"]["content"]


def test_action_card_is_shared_for_in_place_update():
    from runtime.integrations import lark_card

    card_json, err = lark_card.build_card(
        "t", "b", "orange", action_buttons=[{"text": "x", "value": {"action": "todo_approve"}}]
    )
    assert err is None
    assert json.loads(card_json)["config"]["update_multi"] is True
    plain_json, _ = lark_card.build_card("t", "b", "blue")
    assert "update_multi" not in json.loads(plain_json)["config"]


def test_approval_capped_when_list_full(db_session, monkeypatch):
    from app.config import settings
    from app.services import mission_runtime_service as service

    monkeypatch.setattr(settings, "mission_runtime_todo_max", 2)
    runtime = _runtime(db_session)
    service.ensure_todos(db_session, runtime, SETUP[:3])  # setup bypass cap
    row, _ = service.add_todo(db_session, runtime, "Việc ngoài setup")
    _, outcome = service.apply_approval(db_session, row.id, "approve")
    assert outcome == "capped"
    _, after = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert "Việc ngoài setup" not in [t["content"] for t in after]


def test_send_approval_card_builds_action_buttons():
    from app.models.mission_runtime import MissionRuntimeTodo
    from app.services import mission_runtime_service as service

    seen: dict = {}

    def fake_sender(chat_id, card_json):
        seen["chat_id"] = chat_id
        seen["card"] = json.loads(card_json)
        return {"message_id": "om_9", "chat_id": chat_id}

    approval = MissionRuntimeTodo(
        id=42,
        runtime_id="r1",
        content="Việc ngoài setup",
        content_hash="x",
        reason="ngoài setup list — chờ phê duyệt",
    )
    out = service.send_approval_card(chat_id="oc_test", approval=approval, sender=fake_sender)
    assert out["message_id"] == "om_9"
    assert seen["card"]["header"]["template"] == "orange"
    assert "Việc ngoài setup" in seen["card"]["elements"][0]["text"]["content"]
    values = [b["value"] for b in seen["card"]["elements"][1]["actions"]]
    assert all(isinstance(v, dict) for v in values)  # object, never a JSON string
    assert values[0] == {
        "action": "todo_approve",
        "chat_id": "oc_test",
        "approval_id": 42,
    }
    assert values[1]["action"] == "todo_reject"


# --- TodoListMiddleware ---------------------------------------------------


def test_build_deep_agent_attaches_todo_middleware_once(monkeypatch):
    import deepagents
    from langchain.agents.middleware import TodoListMiddleware

    from runtime import deep_agent as deep_agent_module
    from runtime.deep_agent import build_deep_agent

    monkeypatch.setattr(deep_agent_module, "get_chat_model", lambda: object())
    seen: dict = {}

    def fake_create(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(deepagents, "create_deep_agent", fake_create)
    build_deep_agent([], system_prompt="x")
    middleware = seen.get("middleware") or []
    assert sum(isinstance(m, TodoListMiddleware) for m in middleware) == 1
    # Caller đã có sẵn một cái thì không nhân đôi.
    seen.clear()
    build_deep_agent([], system_prompt="x", middleware=[TodoListMiddleware()])
    middleware2 = seen.get("middleware") or []
    assert sum(isinstance(m, TodoListMiddleware) for m in middleware2) == 1


def test_deep_agent_invokes_write_todos_and_carries_final_list(monkeypatch):
    """Middleware thật + fake model: model gọi write_todos, state giữ list."""
    import itertools

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from runtime import deep_agent as deep_agent_module
    from runtime.deep_agent import build_deep_agent

    class _ScriptedModel(GenericFakeChatModel):
        """Fake model cho deepagents: bind_tools của BaseChatModel raise
        NotImplementedError, ở đây trả về chính nó (phản hồi đã script
        sẵn tool_calls nên không cần bind thật)."""

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "c1",
                    "name": "write_todos",
                    "args": {
                        "todos": [
                            {"content": "Làm A", "status": "in_progress"},
                            {"content": "Làm B", "status": "pending"},
                        ]
                    },
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="Xong việc."),
    ]
    monkeypatch.setattr(
        deep_agent_module,
        "get_chat_model",
        lambda: _ScriptedModel(messages=itertools.cycle(responses)),
    )
    agent = build_deep_agent([], system_prompt="test")
    result = asyncio.run(agent.ainvoke({"messages": [HumanMessage(content="làm 2 việc")]}))
    todos = result.get("todos") or []
    assert [t["content"] for t in todos] == ["Làm A", "Làm B"]
    assert todos[0]["status"] == "in_progress"


def test_run_deep_agent_outcome_carries_todos():
    from runtime.deep_agent import run_deep_agent

    class _StubAgent:
        def invoke(self, input_payload, config=None):
            return {
                "messages": [AIMessage(content="done")],
                "todos": [
                    {"content": "Làm A", "status": "completed"},
                    {"content": "", "status": "pending"},
                    {"content": "Làm B", "status": "weird"},
                ],
            }

    outcome = run_deep_agent(_StubAgent(), {"mission_id": "t", "objective": "t"}, {})
    assert outcome["todos"] == [
        {"content": "Làm A", "status": "completed"},
        {"content": "Làm B", "status": "pending"},
    ]


# --- todo block cho worker (§C8 một nửa) ----------------------------------


def _test_map():
    from runtime.skills.map_plan import MapBranch, MapNode, SkillMap

    return SkillMap(
        skill_name="test-flow",
        start="route",
        nodes=[
            MapNode(
                id="route",
                goal="route",
                branches=[
                    MapBranch(when="user wants a file", goto="file"),
                    MapBranch(when="user chats", goto="answer"),
                ],
            ),
            MapNode(id="file", goal="Tạo file", tools=["task"], terminal=True),
            MapNode(id="answer", goal="Trả lời chung", tools=[], terminal=True),
        ],
    )


def _run_flow_with_todos(flow_id, todos):
    from langchain_core.messages import AIMessage as _AIMessage

    from runtime.subgraph.flow import (
        ROUTE_TOOL_NAME,
        build_flow_subgraph,
        run_flow_subgraph,
    )

    seen: dict = {}

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        return _AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": ROUTE_TOOL_NAME,
                    "args": {"flow_id": flow_id},
                    "type": "tool_call",
                }
            ],
        )

    def flow_executor(flow, state, messages):
        seen["flow_id"] = flow.id
        seen["instruction"] = messages[-1].content
        return messages + [_AIMessage(content=f"ran {flow.id}")]

    compiled = build_flow_subgraph(
        _test_map(),
        tools=[],
        system_prompt="base",
        flow_executor=flow_executor,
        route_invoker=route_invoker,
        todos=todos,
        # Flow `file` liệt kê `task` nên phase-2 fail-fast đòi worker:
        # stub pre-compiled để đi qua gate tới flow_executor seam.
        extra_subagents=[object()],
    )
    out = run_flow_subgraph(
        compiled,
        {"mission_id": "test", "objective": "test"},
        {"message": "x"},
        skill_maps=[_test_map()],
        todos=todos,
    )
    return out, seen


def test_flow_todo_block_only_for_task_flow():
    todos = [
        {"content": "Đọc yêu cầu trong chat", "status": "pending"},
        {"content": "Tạo file báo cáo", "status": "in_progress"},
    ]
    _, seen = _run_flow_with_todos("file", todos)
    assert seen["flow_id"] == "file"
    assert "Todo đang làm" in seen["instruction"]
    assert "Đọc yêu cầu trong chat" in seen["instruction"]
    assert "Tạo file báo cáo" in seen["instruction"]
    assert "Khi gọi task cho worker" in seen["instruction"]
    _, seen2 = _run_flow_with_todos("answer", todos)
    assert seen2["flow_id"] == "answer"
    assert "Todo đang làm" not in seen2["instruction"]


def test_flow_outcome_carries_todos_through():
    todos = [{"content": "Đọc yêu cầu trong chat", "status": "pending"}]
    out, _ = _run_flow_with_todos("file", todos)
    assert out["todos"] == todos


# --- lark_card action buttons + lark_send_card ----------------------------


def test_build_card_action_buttons():
    from runtime.integrations import lark_card

    card_json, err = lark_card.build_card(
        "Duyệt thêm việc?",
        "Agent muốn thêm việc.",
        "orange",
        action_buttons=[
            {
                "text": "Đồng ý",
                "type": "primary",
                "value": {"action": "todo_approve", "chat_id": "oc_x", "approval_id": 7},
            },
            {
                "text": "Từ chối",
                "value": {"action": "todo_reject", "chat_id": "oc_x", "approval_id": 7},
            },
        ],
    )
    assert err is None
    card = json.loads(card_json)
    buttons = card["elements"][1]["actions"]
    assert buttons[0]["value"] == {
        "action": "todo_approve",
        "chat_id": "oc_x",
        "approval_id": 7,
    }
    assert buttons[0]["type"] == "primary"
    assert buttons[1]["value"]["action"] == "todo_reject"
    # Link + action cộng chung vào cap 4 nút.
    _, err2 = lark_card.build_card(
        "t",
        "b",
        "blue",
        buttons=[{"text": "a", "url": "https://x.test"}] * 3,
        action_buttons=[
            {"text": "b", "value": {"action": "x"}},
            {"text": "c", "value": {"action": "y"}},
        ],
    )
    assert err2
    _, err3 = lark_card.build_card("t", "b", "blue", action_buttons=[{"text": "b", "value": 42}])
    assert err3
    legacy_json, err4 = lark_card.build_card(
        "t", "b", "blue", action_buttons=[{"text": "b", "value": '{"action": "resolve"}'}]
    )
    assert err4 is None
    assert json.loads(legacy_json)["elements"][1]["actions"][0]["value"] == {"action": "resolve"}
    _, err5 = lark_card.build_card(
        "t", "b", "blue", action_buttons=[{"text": "b", "value": "not json"}]
    )
    assert err5


def test_lark_send_card_action_buttons(monkeypatch):
    import runtime.tools.lark_tools as lark_tools
    from runtime.integrations import lark_client

    seen: dict = {}

    def fake_send(**kw):
        seen.update(kw)
        return {"message_id": "om_card", "chat_id": "oc_dm", "root_id": "om_card"}

    monkeypatch.setattr(lark_client, "send_message", fake_send)
    out = lark_tools.lark_send_card.invoke(
        {
            "title": "Duyệt?",
            "body": "Thêm việc?",
            "receive_id": "oc_dm",
            "receive_id_type": "chat_id",
            "action_buttons": [
                {"text": "Đồng ý", "value": {"action": "todo_approve", "approval_id": 3}}
            ],
        }
    )
    assert out["message_id"] == "om_card"
    assert seen["msg_type"] == "interactive"
    card = json.loads(seen["text"])
    assert card["elements"][1]["actions"][0]["value"]["approval_id"] == 3


# --- F6 gate + todo action ở đường card action ----------------------------


def _frame_state(monkeypatch):
    from services.lark_frame.webhook import FrameConfig, FrameState

    state = FrameState(
        FrameConfig(
            app_id="cli_smoke",
            app_secret="sec",
            verification_token="tok",
            platform_base_url="http://127.0.0.1:9",
            platform_api_key="key",
            allowlist={"ou_1"},
            bot_open_id="ou_bot",
            host="127.0.0.1",
            port=0,
        )
    )
    state.sender_profile = lambda open_id: {"name": "Test", "email": ""}
    return state


def _card_payload(action_value, chat_id="oc_dm"):
    return {
        "action": {"value": json.dumps(action_value)},
        "context": {"open_message_id": "om_card", "open_chat_id": chat_id},
        "operator": {"operator_id": {"open_id": "ou_1", "union_id": "on_1"}},
    }


def test_handle_card_action_todo_approve_enqueues_decision(monkeypatch):
    import services.lark_frame.platform as platform_io
    from services.lark_frame.webhook import handle_card_action

    enqueued: dict = {}

    def fake_enqueue(base_url, api_key, *, mission_id, input_data, session_id, user_id):
        enqueued.update(
            mission_id=mission_id,
            input_data=input_data,
            session_id=session_id,
            user_id=user_id,
        )
        return {"id": "exec-1"}

    monkeypatch.setattr(platform_io, "enqueue", fake_enqueue)
    monkeypatch.setattr(platform_io, "sync_user", lambda *a, **k: {"user_id": "u_1"})
    monkeypatch.setattr(platform_io, "send_or_reply_text", lambda *a, **k: True)
    state = _frame_state(monkeypatch)
    handle_card_action(
        state,
        _card_payload({"action": "todo_approve", "chat_id": "oc_dm", "approval_id": 7}),
    )
    assert enqueued["mission_id"] == MISSION_ID
    data = enqueued["input_data"]
    # F6: slim runtime record đi kèm; card_action để layer-2 nhận diện.
    assert data["mission_runtime"]["mission_id"] == MISSION_ID
    assert data["mission_runtime"]["source"] == "card"
    assert data["card_action"] == "todo_approve"
    assert data["todo_approval"] == {
        "approval_ids": [7],
        "decision": "approve",
        "chat_id": "oc_dm",
    }
    assert enqueued["session_id"].startswith("lark-")


def test_handle_card_action_resolve_unchanged(monkeypatch):
    import services.lark_frame.platform as platform_io
    from services.lark_frame.webhook import handle_card_action

    enqueued: dict = {}
    monkeypatch.setattr(
        platform_io,
        "enqueue",
        lambda base_url, api_key, **kw: enqueued.update(kw) or {"id": "exec-1"},
    )
    monkeypatch.setattr(platform_io, "sync_user", lambda *a, **k: {"user_id": "u_1"})
    monkeypatch.setattr(platform_io, "send_or_reply_text", lambda *a, **k: True)
    state = _frame_state(monkeypatch)
    handle_card_action(
        state,
        _card_payload({"action": "resolve", "chat_id": "oc_dm", "incident_ref": "INC-1"}),
    )
    data = enqueued["input_data"]
    assert data["incident_ref"] == "INC-1"
    assert "todo_approval" not in data
    assert "INC-1" in data["message"]


# --- deep_agent_node: approval branch + load/persist ----------------------


def test_deep_agent_node_applies_todo_approval(db_session):
    from app.services import mission_runtime_service as service
    from runtime.mission_graph import deep_agent_node

    runtime = _runtime(db_session)
    row, _ = service.add_todo(db_session, runtime, "Việc ngoài setup")
    state = {
        "execution_id": "exec-approve",
        "mission_id": MISSION_ID,
        "mission": _mission_dict(),
        "input": {
            "message": "Đã đồng ý thêm việc (phê duyệt [1]).",
            "chat_id": "oc_dm",
            "card_action": "todo_approve",
            "incident_ref": "",
            "mission_runtime": {
                "mission_id": MISSION_ID,
                "session_id": SESSION_ID,
                "thread_id": f"{SESSION_ID}:{MISSION_ID}",
                "source": "card",
            },
            "todo_approval": {
                "approval_ids": [row.id],
                "decision": "approve",
                "chat_id": "oc_dm",
            },
        },
        "session_id": SESSION_ID,
        "mode": "autonomous",
        "plan": [],
        "evidence": [],
        "result": None,
        "status": "RUNNING",
        "errors": [],
        "notes": [],
        "hook_events": [],
    }
    out = asyncio.run(deep_agent_node(state))
    assert out.get("errors") == []
    assert "Việc ngoài setup" in out["result"]["answer"]
    assert out["result"]["actions_taken"] == []
    assert out["result"]["files"] == []
    assert out["evidence"], "approval turn phải có evidence để validate pass"
    _, open_todos = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert "Việc ngoài setup" in [t["content"] for t in open_todos]


def test_deep_agent_node_approval_without_runtime_is_refused(db_session):
    from runtime.mission_graph import deep_agent_node

    state = {
        "execution_id": "exec-nope",
        "mission_id": MISSION_ID,
        "mission": _mission_dict(),
        "input": {
            "message": "approve?",
            "chat_id": "oc_dm",
            "todo_approval": {"approval_ids": [1], "decision": "approve"},
        },
        "session_id": SESSION_ID,
        "mode": "autonomous",
        "plan": [],
        "evidence": [],
        "result": None,
        "status": "RUNNING",
        "errors": [],
        "notes": [],
        "hook_events": [],
    }
    out = asyncio.run(deep_agent_node(state))
    assert out.get("errors"), "không xác định runtime thì từ chối phê duyệt"
    assert "undetermined" in out["errors"][0].lower() or "determined" in out["errors"][0]


# --- migration 0019 --------------------------------------------------------
#
# 0018 (remote, PR #21) dùng DROP TABLE ... CASCADE — Postgres-only,
# SQLite không chạy được — nên upgrade head đầy đủ không chạy trên
# SQLite của VM. 0019 được verify bằng: single head, upgrade 0017 ->
# stamp 0018 -> upgrade head (chỉ chạy 0019), downgrade về 0018, và
# offline --sql. Tran chạy `alembic upgrade head` trên Postgres của
# anh ấy (0018 chạy được ở đó).
#
# Pha 4 (0020, 2026-12-09): head giờ là 0020 — các test head/upgrade
# dưới đây assert 0020; phần 0019 (bảng + cột) vẫn được kiểm tra
# trong cùng chuỗi upgrade.

REPO = pathlib.Path(__file__).resolve().parents[1]


def _alembic(tmp_path, *args):
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{tmp_path / 'migrate-test.db'}"
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _tables(db_path):
    conn = sqlite3.connect(db_path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _version(db_path):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT version_num FROM alembic_version_agentic_runtime").fetchall()
    finally:
        conn.close()


def test_alembic_single_head_is_0019(tmp_path):
    # Pha 4: head giờ là 0020 (tên test giữ lại để chỉ rõ chuỗi 0019
    # vẫn là mắt xích — xem test_alembic_0020_* trong phase4).
    result = _alembic(tmp_path, "heads")
    assert result.returncode == 0, result.stderr
    heads = [ln.split()[0] for ln in result.stdout.splitlines() if "(head)" in ln]
    assert heads == ["0020_mission_runtime_phase4"]


def test_alembic_0019_upgrade_then_downgrade_sqlite(tmp_path):
    db_path = tmp_path / "migrate-test.db"
    result = _alembic(tmp_path, "upgrade", "0017_audit_resolved_upstream")
    assert result.returncode == 0, result.stderr
    # 0018 là Postgres-only (CASCADE) nên stamp thay vì chạy trên SQLite.
    result = _alembic(tmp_path, "stamp", "0018_drop_rag_tables")
    assert result.returncode == 0, result.stderr
    # Pha 4: upgrade head chạy 0019 + 0020 (0020 thêm generation /
    # work_state / executions.mission_runtime_id).
    result = _alembic(tmp_path, "upgrade", "head")
    assert result.returncode == 0, result.stderr
    assert _version(db_path) == [("0020_mission_runtime_phase4",)]
    assert {"mission_runtimes", "mission_runtime_todos"} <= _tables(db_path)
    conn = sqlite3.connect(db_path)
    try:
        runtime_cols = [r[1] for r in conn.execute("PRAGMA table_info(mission_runtimes)")]
        todo_cols = [r[1] for r in conn.execute("PRAGMA table_info(mission_runtime_todos)")]
    finally:
        conn.close()
    assert "is_active" in runtime_cols and "rounds_completed" in runtime_cols
    assert "content_hash" in todo_cols and "card_message_id" in todo_cols
    result = _alembic(tmp_path, "downgrade", "0018_drop_rag_tables")
    assert result.returncode == 0, result.stderr
    assert _version(db_path) == [("0018_drop_rag_tables",)]
    assert "mission_runtimes" not in _tables(db_path)
    assert "mission_runtime_todos" not in _tables(db_path)


def test_alembic_0019_offline_sql_creates_tables(tmp_path):
    # Chỉ render riêng 0019: render toàn chuỗi từ base fail ở 0002
    # (batch mode SQLite cần live connection — giới hạn có sẵn của repo,
    # không phải của 0019).
    result = _alembic(
        tmp_path,
        "upgrade",
        "0018_drop_rag_tables:0019_mission_runtime_todos",
        "--sql",
    )
    assert result.returncode == 0, result.stderr
    assert "CREATE TABLE mission_runtimes" in result.stdout
    assert "CREATE TABLE mission_runtime_todos" in result.stdout
