"""Mission runtime — pha cuối (2026-12-09): cap riêng worker (W2) +
enforce subagent_type (W4) + hardening đường card action (F6 còn lại).

Local only (NOT pushed, per the no-test-push rule). No Postgres thật,
no Lark thật, no model thật: SQLite in-memory (conftest) cho service,
fake handler cho middleware, fake platform_io cho frame — cùng stubs
với các test pha 2/3/4.

Quy ước được test ở đây (ghi rõ trong docs/mission-runtime.md):
- W2: worker có pool riêng (SharedRunCounters riêng qua
  for_subagent(worker_budget=...)); tran 2026-12-10: trần 100 tool
  call / run (chống lặp) + 300000 token model (input+output) / run;
  token cap kết quả tool mặc định TẮT (0). Cap tính theo run, không
  theo từng lần gọi `task`.
- W4: `task` với subagent_type không khai → deny (kèm danh sách type
  khả dụng); thiếu type cũng deny khi mission đã khai subagents
  (ngay cả mission 1 worker vẫn có GP subagent ẩn nên không có "type
  duy nhất" để mặc định). Mission không mang `execution` → không
  enforce (deepagents tự validate) — các test pha 2 xây middleware
  không mission vẫn pass.
- F6: mọi card action đều qua resolve + gate; action lạ / thiếu
  approval id / binding sang mission khác → từ chối, không enqueue;
  approve cho runtime đã expired/stale hoặc sai chat → không đổi row.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

from langchain_core.messages import ToolMessage
from sqlalchemy import update as sa_update

from app.models.mission_runtime import (
    RUNTIME_STATUS_EXPIRED,
    TODO_STATUS_PENDING,
    TODO_STATUS_PENDING_APPROVAL,
    TODO_STATUS_REJECTED,
    MissionRuntimeRow,
)
from runtime.hooks.middleware import HookMiddleware
from runtime.hooks.registry import HookRegistry
from runtime.mission_runtime import (
    MISSION_RUNTIME_INPUT_KEY,
    WorkerBudget,
    declared_subagent_types,
    slim_runtime_dict,
)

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
        "execution": {
            "mode": "autonomous",
            "subagents": [
                {"agent_id": "agent_lark_worker", "name": "lark-worker", "sandbox": True}
            ],
        },
    }


def _runtime_dict():
    from runtime.mission_runtime import resolve_mission_runtime

    return resolve_mission_runtime(
        MISSION_ID, SESSION_ID, {"message": "x"}, mission=_mission_dict()
    )


def _tool_request(name="task", args=None, call_id="tc1"):
    from langchain.agents.middleware import ToolCallRequest

    return ToolCallRequest(
        tool_call={"name": name, "args": args or {}, "id": call_id},
        tool=None,
        state={},
        runtime=None,
    )


def _middleware(**kwargs):
    return HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1", **kwargs)


def _handler(content="ok", ran=None):
    def handler(request):  # noqa: ARG001
        if ran is not None:
            ran.append(1)
        return ToolMessage(content=content, tool_call_id="tc1")

    return handler


def _worker_middleware(parent, budget=None, allowed_tools=None):
    return HookMiddleware.for_subagent(
        parent,
        allowed_tools=allowed_tools,
        worker_budget=(
            budget if budget is not None else WorkerBudget(max_tool_calls=2)
        ),
    )


# --- W2: cap riêng worker ------------------------------------------------


def test_worker_budget_defaults_are_tran_decisions():
    """Tran 2026-12-10: 100 calls (loop ceiling) + 300000 model tokens."""
    budget = WorkerBudget.from_mission({})
    assert budget.max_tool_calls == 100
    assert budget.max_tokens == 300000
    assert budget.max_result_tokens == 0
    # Ghi đè theo mission YAML thắng config.
    budget = WorkerBudget.from_mission(
        {"execution": {"worker_budget": {"max_tool_calls": 3, "max_result_tokens": 500}}}
    )
    assert budget.max_tool_calls == 3
    assert budget.max_result_tokens == 500
    # Giá trị hỏng -> về default, không crash.
    budget = WorkerBudget.from_mission(
        {"execution": {"worker_budget": {"max_tool_calls": "nhiều"}}}
    )
    assert budget.max_tool_calls == 100


def test_declared_subagent_types():
    assert declared_subagent_types(_mission_dict()) == {
        "general-purpose",
        "lark-worker",
        "agent_lark_worker",
    }
    assert declared_subagent_types({"mission_id": MISSION_ID, "execution": {}}) == {
        "general-purpose"
    }
    assert declared_subagent_types({}) is None
    assert declared_subagent_types(None) is None


def test_worker_budget_blocks_at_cap_sync():
    """Worker chạm cap riêng thì bị chặn dù main còn budget."""
    parent = _middleware(mission_runtime=_runtime_dict(), mission=_mission_dict())
    worker = _worker_middleware(parent, WorkerBudget(max_tool_calls=2))
    ran: list = []
    for _ in range(2):
        result = worker.wrap_tool_call(
            _tool_request(name="execute", args={}), _handler(ran=ran)
        )
        assert result.status == "success"
    assert len(ran) == 2
    denied = worker.wrap_tool_call(
        _tool_request(name="execute", args={}), _handler(ran=ran)
    )
    assert denied.status == "error"
    assert "Worker tool budget exhausted" in denied.content
    assert "cap 2" in denied.content
    assert len(ran) == 2  # tool thứ 3 không chạy
    assert worker.shared_counters.snapshot_tool_calls() == 2
    # Pool tách bạch: main không bị trừ gì.
    assert parent.shared_counters.snapshot_tool_calls() == 0
    assert worker.shared_counters is not parent.shared_counters


def test_worker_budget_blocks_at_cap_async():
    parent = _middleware(mission_runtime=_runtime_dict(), mission=_mission_dict())
    worker = _worker_middleware(parent, WorkerBudget(max_tool_calls=1))
    ran: list = []

    async def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="ok", tool_call_id="tc1")

    first = asyncio.run(
        worker.awrap_tool_call(_tool_request(name="execute", args={}), handler)
    )
    assert first.status == "success"
    denied = asyncio.run(
        worker.awrap_tool_call(_tool_request(name="execute", args={}), handler)
    )
    assert denied.status == "error"
    assert "Worker tool budget exhausted" in denied.content
    assert len(ran) == 1


def test_worker_budget_separate_from_main_cap():
    """Main chạm cap thì worker không dùng ké — và ngược lại.

    Main hết slot call-cap cho tool "x" (cap 1) nhưng worker gọi "x"
    vẫn chạy (pool riêng, per-tool cap của parent không copy sang
    worker — bound của worker là total cap của nó).
    """
    parent = _middleware(
        mission_runtime=_runtime_dict(),
        mission=_mission_dict(),
        tool_budget_tools=frozenset({"x"}),
        tool_budget_max_calls={"x": 1},
        tool_budget_max_result_tokens=0,
    )
    ran: list = []
    assert (
        parent.wrap_tool_call(_tool_request(name="x", args={}), _handler(ran=ran)).status
        == "success"
    )
    blocked = parent.wrap_tool_call(
        _tool_request(name="x", args={}), _handler(ran=ran)
    )
    assert blocked.status == "error"
    assert "call cap 1 reached" in blocked.content
    assert len(ran) == 1

    worker = _worker_middleware(
        parent, WorkerBudget(max_tool_calls=10), allowed_tools=["x"]
    )
    assert (
        worker.wrap_tool_call(_tool_request(name="x", args={}), _handler(ran=ran)).status
        == "success"
    )
    assert len(ran) == 2
    assert parent.shared_counters.tool_budget_calls.get("x", 0) == 1
    assert worker.shared_counters.snapshot_tool_calls() == 1


def test_worker_token_cap_charges_worker_pool_only():
    """Token cap của worker (khi bật) chỉ trừ pool worker, không trừ main."""
    parent = _middleware(mission_runtime=_runtime_dict(), mission=_mission_dict())
    worker = _worker_middleware(
        parent,
        WorkerBudget(max_tool_calls=10, max_result_tokens=100),
        allowed_tools=["execute"],
    )
    long_result = "x" * 800  # ~200 tokens ước tính, vượt cap 100
    result = worker.wrap_tool_call(
        _tool_request(name="execute", args={}), _handler(content=long_result)
    )
    assert result.status == "success"
    assert len(result.content) < len(long_result)  # bị truncate theo cap worker
    assert worker.shared_counters.tool_budget_tokens_used > 0
    assert parent.shared_counters.tool_budget_tokens_used == 0


def test_gp_subagent_still_shares_parent_pool():
    """GP subagent (không truyền worker_budget) giữ hành vi cũ: chung pool."""
    parent = _middleware(mission_runtime=_runtime_dict(), mission=_mission_dict())
    gp = HookMiddleware.for_subagent(parent)
    assert gp.worker_budget is None
    assert gp.shared_counters is parent.shared_counters


# --- W4: enforce subagent_type --------------------------------------------


def test_subagent_type_declared_passes():
    middleware = _middleware(
        mission=_mission_dict(),
        input_data={MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict())},
    )
    ran: list = []
    for subagent_type in ("lark-worker", "general-purpose", "agent_lark_worker"):
        result = middleware.wrap_tool_call(
            _tool_request(
                name="task",
                args={"subagent_type": subagent_type, "description": "làm file"},
            ),
            _handler(ran=ran),
        )
        assert result.status == "success", subagent_type
    assert len(ran) == 3


def test_subagent_type_unknown_denied_sync_and_async():
    middleware = _middleware(
        mission=_mission_dict(),
        input_data={MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict())},
    )
    ran: list = []
    denied = middleware.wrap_tool_call(
        _tool_request(
            name="task",
            args={"subagent_type": "research-pro", "description": "x"},
        ),
        _handler(ran=ran),
    )
    assert denied.status == "error"
    assert "research-pro" in denied.content
    assert "lark-worker" in denied.content  # liệt kê type khả dụng
    assert "general-purpose" in denied.content
    assert ran == []  # tool không chạy
    assert middleware.shared_counters.snapshot_tool_calls() == 0

    async def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="ok", tool_call_id="tc1")

    denied_async = asyncio.run(
        middleware.awrap_tool_call(
            _tool_request(
                name="task",
                args={"subagent_type": "research-pro", "description": "x"},
            ),
            handler,
        )
    )
    assert denied_async.status == "error"
    assert ran == []


def test_subagent_type_missing_denied_when_declared():
    """Thiếu type thì deny — không mặc định vì vẫn còn GP subagent ẩn."""
    middleware = _middleware(
        mission=_mission_dict(),
        input_data={MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict())},
    )
    ran: list = []
    denied = middleware.wrap_tool_call(_tool_request(name="task"), _handler(ran=ran))
    assert denied.status == "error"
    assert "subagent_type is required" in denied.content
    assert "lark-worker" in denied.content
    assert ran == []


def test_subagent_type_unenforced_without_mission_execution():
    """Mission không mang `execution` -> không enforce (deepagents tự
    validate); các test pha 2 xây middleware không mission vẫn pass."""
    middleware = _middleware(
        input_data={MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict())}
    )
    ran: list = []
    result = middleware.wrap_tool_call(_tool_request(name="task"), _handler(ran=ran))
    assert result.status == "success"
    assert ran == [1]


def test_subagent_type_check_does_not_gate_other_tools():
    middleware = _middleware(mission=_mission_dict())
    ran: list = []
    result = middleware.wrap_tool_call(
        _tool_request(name="lark_reply_message"), _handler(ran=ran)
    )
    assert result.status == "success"
    assert ran == [1]


# --- F6 hardening: service-level approval ---------------------------------


def _runtime(db_session, setup=None):
    from app.services import mission_runtime_service as service

    return service.ensure_runtime(
        db_session,
        mission_id=MISSION_ID,
        session_id=SESSION_ID,
        source="mode",
        setup_todos=list(setup if setup is not None else SETUP),
    )


def _set_old(db_session, row, days: float) -> None:
    """Move a runtime row's last activity into the past (phase-4 pattern:
    Core UPDATE — ORM attribute set would be overwritten by onupdate)."""
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    db_session.execute(
        sa_update(MissionRuntimeRow).where(MissionRuntimeRow.id == row.id).values(
            updated_at=old
        )
    )
    db_session.commit()
    db_session.expire_all()


def test_approval_rejects_expired_runtime(db_session):
    """Approve cho runtime đã expired -> runtime_inactive, row không đổi."""
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    row, _ = service.add_todo(db_session, runtime, "Việc ngoài setup")
    assert row.status == TODO_STATUS_PENDING_APPROVAL
    runtime.status = RUNTIME_STATUS_EXPIRED
    db_session.commit()
    decided, outcome = service.apply_approval(db_session, row.id, "approve")
    assert outcome == "runtime_inactive"
    assert decided.status == TODO_STATUS_PENDING_APPROVAL
    assert "Việc ngoài setup" not in [
        t["content"] for t in service.list_open_todos(db_session, runtime.id)
    ]


def test_approval_expires_stale_active_runtime(db_session):
    """Runtime active nhưng stale > 1 ngày: approve -> hết hạn + từ chối."""
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    row, _ = service.add_todo(db_session, runtime, "Việc ngoài setup")
    _set_old(db_session, runtime, days=2)
    decided, outcome = service.apply_approval(db_session, row.id, "approve")
    assert outcome == "runtime_inactive"
    assert decided.status == TODO_STATUS_PENDING_APPROVAL
    db_session.expire_all()
    assert db_session.get(MissionRuntimeRow, runtime.id).status == RUNTIME_STATUS_EXPIRED


def test_approval_rejects_wrong_chat(db_session):
    """Approve từ chat khác với chat của todo -> wrong_chat, row không đổi."""
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    row, _ = service.add_todo(
        db_session, runtime, "Việc ngoài setup", chat_id="oc_chat_a"
    )
    decided, outcome = service.apply_approval(
        db_session, row.id, "approve", expected_chat_id="oc_chat_b"
    )
    assert outcome == "wrong_chat"
    assert decided.status == TODO_STATUS_PENDING_APPROVAL
    # Đúng chat thì duyệt bình thường.
    decided, outcome = service.apply_approval(
        db_session, row.id, "approve", expected_chat_id="oc_chat_a"
    )
    assert outcome == "approved"
    assert decided.status == TODO_STATUS_PENDING


def test_approval_reject_after_approve_is_idempotent(db_session):
    """Approve 2 lần idempotent; reject sau approve không đổi trạng thái."""
    from app.services import mission_runtime_service as service

    runtime = _runtime(db_session)
    row, _ = service.add_todo(db_session, runtime, "Việc ngoài setup")
    decided, outcome = service.apply_approval(db_session, row.id, "approve")
    assert outcome == "approved" and decided.status == TODO_STATUS_PENDING
    _, outcome2 = service.apply_approval(db_session, row.id, "approve")
    assert outcome2 == "not_pending"
    _, outcome3 = service.apply_approval(db_session, row.id, "reject")
    assert outcome3 == "not_pending"
    db_session.expire_all()
    assert (
        db_session.get(MissionRuntimeRow, runtime.id) is not None
    )
    from app.models.mission_runtime import MissionRuntimeTodo

    assert db_session.get(MissionRuntimeTodo, row.id).status == TODO_STATUS_PENDING
    # Reject một việc khác vẫn chạy bình thường (không phải "cấm reject").
    row_b, _ = service.add_todo(db_session, runtime, "Việc B ngoài setup")
    _, outcome4 = service.apply_approval(db_session, row_b.id, "reject")
    assert outcome4 == "rejected"
    assert db_session.get(MissionRuntimeTodo, row_b.id).status == TODO_STATUS_REJECTED


# --- F6 hardening: handle_card_action -------------------------------------


def _frame_state(monkeypatch):
    from services.lark_frame.webhook import FrameConfig, FrameState

    cfg = FrameConfig(
        app_id="cli_test",
        app_secret="secret",
        verification_token="token",
        platform_api_key="key",
        allowlist={"ou_1"},
        bot_open_id="ou_bot",
        mission_id=MISSION_ID,
    )
    state = FrameState(cfg)
    return state


def _card_payload(action_value, open_message_id="om_card1"):
    return {
        "type": "card.action.trigger",
        "action": {"value": json.dumps(action_value)},
        "context": {"open_message_id": open_message_id},
        "operator": {"operator_id": {"open_id": "ou_1", "user_id": "u_1"}},
    }


def _stub_platform(monkeypatch, state):
    from services.lark_frame import platform as platform_io

    calls: dict = {"sent": [], "enqueued": [], "synced": []}
    monkeypatch.setattr(
        platform_io,
        "send_or_reply_text",
        lambda *a, **k: calls["sent"].append((a, k)),
    )
    monkeypatch.setattr(
        platform_io,
        "sync_user",
        lambda *a, **k: calls["synced"].append((a, k)) or {"user_id": "u_1"},
    )
    monkeypatch.setattr(
        platform_io,
        "enqueue",
        lambda *a, **k: calls["enqueued"].append((a, k)),
    )
    monkeypatch.setattr(
        platform_io, "fetch_lark_contact", lambda *a, **k: {}
    )
    return calls


def test_card_unknown_action_refused_without_execution(monkeypatch):
    """MỌI action card đều resolve + gate: action lạ -> từ chối, không enqueue."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    handle_card_action(
        state,
        _card_payload({"action": "explode", "chat_id": "oc_g", "incident_ref": "om_a"}),
    )
    assert calls["enqueued"] == []
    assert len(calls["sent"]) == 1
    assert "chưa rõ nút này" in str(calls["sent"][0])


def test_card_todo_approve_without_approval_id_refused(monkeypatch):
    """todo_approve không kèm approval id -> từ chối, không enqueue."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    handle_card_action(
        state,
        _card_payload({"action": "todo_approve", "chat_id": "oc_g"}),
    )
    assert calls["enqueued"] == []
    assert len(calls["sent"]) == 1
    assert "chưa rõ bạn duyệt việc nào" in str(calls["sent"][0])


def test_card_todo_reject_without_approval_id_refused(monkeypatch):
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    handle_card_action(
        state,
        _card_payload({"action": "todo_reject", "chat_id": "oc_g", "approval_ids": []}),
    )
    assert calls["enqueued"] == []


def test_card_known_actions_still_enqueue(monkeypatch):
    """Resolve + todo_approve có id vẫn enqueue như trước (không regression)."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    handle_card_action(
        state,
        _card_payload(
            {"action": "resolve", "chat_id": "oc_g", "incident_ref": "om_a"}
        ),
    )
    assert len(calls["enqueued"]) == 1
    handle_card_action(
        state,
        _card_payload(
            {"action": "todo_approve", "chat_id": "oc_g", "approval_id": 7},
            open_message_id="om_card2",
        ),
    )
    assert len(calls["enqueued"]) == 2
    enqueued_input = calls["enqueued"][1][1].get("input_data") or calls["enqueued"][1][0]
    assert enqueued_input["todo_approval"]["approval_ids"] == [7]
    assert enqueued_input["todo_approval"]["decision"] == "approve"


def test_card_mission_mismatch_refused(monkeypatch):
    """Card cho mission A nhưng session bind sang mission B -> từ chối."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    monkeypatch.setattr(
        state.seen,
        "get_key",
        lambda key: json.dumps(
            {"mission_id": "other_mission", "source": "binding", "at": "2026-12-09"}
        ),
    )
    handle_card_action(
        state,
        _card_payload(
            {"action": "resolve", "chat_id": "oc_g", "incident_ref": "om_a"}
        ),
    )
    assert calls["enqueued"] == []
    assert len(calls["sent"]) == 1
    assert "other_mission" in str(calls["sent"][0])


def test_card_refused_click_does_not_consume_dedupe_key(monkeypatch):
    """Click bị từ chối (mission mismatch) không tiêu dedupe key: sửa binding rồi bấm lại vẫn đi qua."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    binding = {"mission_id": "other_mission"}
    monkeypatch.setattr(
        state.seen,
        "get_key",
        lambda key: json.dumps({**binding, "source": "binding", "at": "2026-12-09"}),
    )
    payload = _card_payload(
        {"action": "resolve", "chat_id": "oc_g", "incident_ref": "om_a"}
    )
    action = payload["action"]
    key = state.seen_key(
        state.default_app,
        f"card:{payload['context']['open_message_id']}:{action['value']}",
    )
    handle_card_action(state, payload, key)
    assert calls["enqueued"] == []
    assert not state.seen.contains(key)
    binding["mission_id"] = MISSION_ID
    handle_card_action(state, payload, key)
    assert len(calls["enqueued"]) == 1
    # A real duplicate of the accepted click is still dropped.
    handle_card_action(state, payload, key)
    assert len(calls["enqueued"]) == 1


def test_card_same_mission_binding_passes(monkeypatch):
    """Binding đúng mission của card -> enqueue bình thường."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    monkeypatch.setattr(
        state.seen,
        "get_key",
        lambda key: json.dumps(
            {"mission_id": MISSION_ID, "source": "binding", "at": "2026-12-09"}
        ),
    )
    handle_card_action(
        state,
        _card_payload(
            {"action": "resolve", "chat_id": "oc_g", "incident_ref": "om_a"}
        ),
    )
    assert len(calls["enqueued"]) == 1


def test_card_no_binding_means_fail_open(monkeypatch):
    """Redis không có binding (get_key None) -> không chặn card (advisory)."""
    from services.lark_frame.webhook import handle_card_action

    state = _frame_state(monkeypatch)
    calls = _stub_platform(monkeypatch, state)
    monkeypatch.setattr(state.seen, "get_key", lambda key: None)
    handle_card_action(
        state,
        _card_payload(
            {"action": "escalate", "chat_id": "oc_g", "incident_ref": "om_a"}
        ),
    )
    assert len(calls["enqueued"]) == 1


def test_apply_todo_approval_empty_ids_refused():
    """Đường graph cũng từ chối todo_approval không id (defense in depth)."""
    import asyncio as _asyncio

    from runtime.mission_graph import _apply_todo_approval

    state = {
        "mission": _mission_dict(),
        "input": {
            "message": "x",
            "card_action": "todo_approve",
            "mission_runtime": slim_runtime_dict(_runtime_dict()),
            "todo_approval": {"approval_ids": [], "decision": "approve"},
        },
        "session_id": SESSION_ID,
        "mission_id": MISSION_ID,
    }
    result = _asyncio.run(
        _apply_todo_approval(
            state,
            _mission_dict(),
            state["input"],
            state["input"]["todo_approval"],
        )
    )
    assert result.get("errors"), "empty approval ids must be refused"
    assert "approval id" in result["errors"][0]


def test_gate_refusal_text_is_rate_limited(monkeypatch):
    """User bị gate chặn spam liên tục -> bot chỉ trả lời trong hạn mức refusal/giờ."""
    from types import SimpleNamespace

    from services.lark_frame.routing import NormalizedMessage, RouteDecision
    from services.lark_frame.webhook import (
        CRM_GATE_REFUSAL_TEXT,
        FrameState,
        dispatch_message_to_openmausbot,
    )

    state = _frame_state(monkeypatch)
    state.config.user_gate = True
    state.config.crm_app_id, state.config.crm_app_secret = "cli_crm", "s"
    state = FrameState(state.config)
    calls = _stub_platform(monkeypatch, state)
    monkeypatch.setattr(
        state.identity,
        "resolve",
        lambda *a, **k: SimpleNamespace(outcome="unknown", identity=None),
    )
    for i in range(state.rate_limiter.refusal_per_hour + 3):
        msg = NormalizedMessage(
            message_id=f"om_{i}", root_id="", chat_id="oc_dm", chat_type="p2p",
            sender_type="user", sender_id={"open_id": "ou_x"}, text="hi",
            mentions=[], msg_type="text",
        )
        assert dispatch_message_to_openmausbot(
            state, msg, RouteDecision(action="route", reason="ok"), state.crm_app
        ) == 200
    refusals = [c for c in calls["sent"] if CRM_GATE_REFUSAL_TEXT in str(c)]
    assert len(refusals) == state.rate_limiter.refusal_per_hour
