"""Fast router endpoint (POST /router/route) + flush task.

Local only (NOT pushed, per the no-test-push rule). The mission is
created via POST /missions with a router-enabled harness; dispatch is
stubbed (no broker); Redis is a FakeRedis via monkeypatched
``broker_redis`` where the path needs it.
"""

import pytest
from langchain_core.messages import AIMessage

from app.services import execution_service
from app.worker.tasks import flush_router_pending
from runtime.router.pending import append_turn, turn_record

MISSION_ID = "router_test_mission"

MISSION_PAYLOAD = {
    "id": MISSION_ID,
    "name": "Router Test",
    "version": 1,
    "objective": "Test mission for the fast router.",
    "input_schema": {
        "type": "object",
        "properties": {
            "message": {"type": "string"},
            "chat_id": {"type": "string"},
            "chat_type": {"type": "string"},
            "sender_id": {"type": "object"},
            "message_id": {"type": "string"},
            "root_id": {"type": "string"},
            "router_prior_turns": {"type": "array"},
            "router_flow": {"type": "string"},
            "mode": {"type": "string"},
        },
        "anyOf": [
            {"required": ["message", "chat_id"]},
            {"required": ["mode"]},
        ],
    },
    "output_schema": {"type": "object", "properties": {}},
    "execution_config": {
        "mode": "hybrid",
        "agent_id": "agent_lark_me",
        "skills": ["agent-lark", "session-memory"],
        "harness": {
            "router": {
                "enabled": True,
                "hold_seconds": 20,
                "max_pending_turns": 5,
                "max_pending_chars": 2000,
                "prompt_tokens": 1024,
                "route_timeout_seconds": 3,
                "canned_replies": {"greeting": "Chào bạn!"},
                "fallback_decision": "execute",
                "model": None,
            }
        },
    },
    "capabilities": ["lark_messaging", "lark_tasks"],
    "agent_id": "agent_lark_me",
}


def _route_body(**overrides):
    body = {
        "mission_id": MISSION_ID,
        "channel": "lark",
        "session_id": "lark-abc123",
        "message": {
            "text": "chào bot",
            "message_id": "om_1",
            "chat_id": "oc_test",
            "chat_type": "dm",
        },
        "sender": {"open_id": "ou_1", "union_id": "on_1", "user_id": "u_1"},
    }
    body.update(overrides)
    return body


def _create_mission(client, enabled=True):
    payload = dict(MISSION_PAYLOAD)
    if not enabled:
        import copy

        payload = copy.deepcopy(MISSION_PAYLOAD)
        payload["execution_config"]["harness"]["router"]["enabled"] = False
    response = client.post("/missions", json=payload)
    assert response.status_code == 201, response.text
    return response


class FakeRedis:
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


def _decision_message(**args):
    base = {
        "flow_id": None,
        "skill": None,
        "intent": "x",
        "missing_info": [],
        "reply": "",
    }
    base.update(args)
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "select_decision", "args": base, "id": "c1", "type": "tool_call"}
        ],
    )


@pytest.fixture
def fake_router_model(monkeypatch):
    """Stub the router's fast-model call; records each call's tool spec.

    Phase 2 (F2, rules-only): the graph makes ONE model call for an
    execute turn — ``select_decision`` (understand). ``resolve_mission``
    makes no model call anymore (the phase-1 ``select_mission``
    auto-answer is deleted); execute tests resolve the mission by
    rules (e.g. ``card_action`` on the request body).
    """
    calls: list = []
    answers: list = []

    def fake_model(deps, state, messages, tool_spec, timeout):
        calls.append(tool_spec)
        return answers.pop(0)

    async def fake_amodel(deps, state, messages, tool_spec, timeout):
        # Phase E (local-only): the async router calls
        # ainvoke_router_model; the sync fake above still serves the
        # sync understand_node tests.
        return fake_model(deps, state, messages, tool_spec, timeout)

    monkeypatch.setattr(
        "runtime.router.understand.invoke_router_model", fake_model
    )
    monkeypatch.setattr(
        "runtime.router.understand.ainvoke_router_model", fake_amodel
    )
    return answers, calls


@pytest.fixture
def stub_dispatch(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        execution_service, "dispatch_execution", lambda eid, *a, **k: calls.append(eid)
    )
    return calls


# --- endpoint ---


def test_route_unknown_mission_404(client):
    response = client.post("/router/route", json=_route_body(mission_id="nope"))
    assert response.status_code == 404


def test_route_invalid_session_id_422(client):
    _create_mission(client)
    response = client.post(
        "/router/route", json=_route_body(session_id="bad id with spaces!")
    )
    assert response.status_code == 422


def test_route_greeting_fast_answer(client, fake_router_model):
    """E1/C1 (tran 2026-12-08, overrides AR-19 for bare greetings
    only): a bare greeting is answered from the mission's canned reply
    by the rules layer — no model call, no execution."""
    answers, calls = fake_router_model
    answers.append(_decision_message(decision="fast_answer", reply_key="greeting"))
    _create_mission(client)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["action"] == "fast_answer"
    assert body["reply"] == "Chào bạn!"
    assert len(calls) == 0  # rules greeting: the model is never called


def test_route_opens_mlflow_trace_with_session(
    client, monkeypatch, fake_router_model
):
    """#9 round 2: every router turn gets one MLflow trace carrying
    the session + mission, and the decision is recorded on it."""
    import contextlib

    import app.routers.fast_router as fast_router_module

    calls: list = []

    @contextlib.contextmanager
    def _recording_trace(session_id, mission_id):
        calls.append(("trace_open", session_id, mission_id))
        span = object()
        yield span
        calls.append(("trace_close", session_id, mission_id))

    def _recording_result(span, **kwargs):
        calls.append(("trace_result", kwargs.get("decision"), kwargs.get("flow_id")))

    monkeypatch.setattr(
        fast_router_module, "mlflow_router_trace", _recording_trace
    )
    monkeypatch.setattr(
        fast_router_module, "set_router_trace_result", _recording_result
    )
    fake_router_model[0].append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    _create_mission(client)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "fast_answer"
    assert ("trace_open", "lark-abc123", MISSION_ID) in calls
    assert ("trace_result", "fast_answer", None) in calls
    assert ("trace_close", "lark-abc123", MISSION_ID) in calls


def test_route_execute_creates_execution(client, stub_dispatch, fake_router_model):
    """AR-19: the fast model classifies the turn as execute with no
    flow — the execution is created without a router_flow hint; the
    in-execution flow router picks the flow.

    F2 (phase 2): the mission resolves by rules — the request carries
    a card_action naming this mission, so resolve_mission determines
    it without a model call.
    """
    fake_router_model[0].append(_decision_message(decision="execute"))
    _create_mission(client)
    body = _route_body()
    body["message"]["text"] = "xem task của tôi"
    body["card_action"] = {"mission_id": MISSION_ID, "action": "resolve"}
    response = client.post("/router/route", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["action"] == "execute"
    assert data["execution_id"]
    assert data["flow"] is None
    assert stub_dispatch == [data["execution_id"]]
    # E4: a normal execute carries no fallback and no errors.
    assert data["fallback"] is None
    assert data["errors"] == []
    # The execution row exists (no flow hint on it).
    got = client.get(f"/executions/{data['execution_id']}")
    assert got.status_code == 200
    # Phase 2 plumbing: the slim mission_runtime record rides in the
    # execution input for the layer-2 gate.
    from app.core.db import SessionLocal
    from app.models import Execution

    db = SessionLocal()
    try:
        row = db.get(Execution, data["execution_id"])
        assert row is not None
        runtime = (row.input or {}).get("mission_runtime")
        assert runtime is not None
        assert runtime["mission_id"] == MISSION_ID
        assert runtime["source"] == "card"
    finally:
        db.close()


def test_route_model_failure_undetermined_clarifies(client, monkeypatch, stub_dispatch):
    """D1(a) + E4 at the endpoint: the decision model fails and the
    mission is undetermined → the response is a clarify fast_answer
    carrying fallback + errors (not a silent execute).

    2026-12-09 (F7 mới, single-mission rule — REWRITTEN, assertion
    changed, not just setup): the endpoint loads exactly ONE mission
    and the request carries no way to supply a 2-mission catalog, so
    the single-mission rule now resolves it and the model failure
    fails open to D1(b) ``execute`` with ``fallback=model_unavailable``
    instead of clarifying. The test keeps checking the endpoint
    fail-open surface (fallback + errors visible, execution created
    and dispatched) under the new behaviour; the D1(a) clarify tier
    is still covered by the unit tests with a 2-mission catalog."""
    _create_mission(client)

    def boom(deps, state, messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    async def aboom(deps, state, messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    monkeypatch.setattr("runtime.router.understand.invoke_router_model", boom)
    monkeypatch.setattr("runtime.router.understand.ainvoke_router_model", aboom)
    body = _route_body()
    body["message"]["text"] = "xem task của tôi"
    response = client.post("/router/route", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["action"] == "execute"
    assert data["execution_id"]
    assert data["flow"] is None
    assert stub_dispatch == [data["execution_id"]]
    assert data["fallback"] == "model_unavailable"
    assert any("429 quota" in e for e in data["errors"])


def test_route_disabled_router_falls_back_to_enqueue(client, stub_dispatch):
    _create_mission(client, enabled=False)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["action"] == "execute"
    assert data["execution_id"]
    assert data["fallback"] == "router_disabled"
    assert stub_dispatch == [data["execution_id"]]


def test_route_rate_limited_falls_back_to_enqueue(client, stub_dispatch, monkeypatch):
    _create_mission(client)
    monkeypatch.setattr(
        "app.routers.fast_router.check_router_rate_limit", lambda mission_id: False
    )
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["action"] == "execute"
    assert data["fallback"] == "router_rate_limited"


def test_route_hold_schedules_flush(client, monkeypatch):
    _create_mission(client)
    redis = FakeRedis()
    monkeypatch.setattr(
        "runtime.router.pending.broker_redis", lambda: redis
    )
    scheduled = []
    monkeypatch.setattr(
        "runtime.router.nodes._schedule_flush_real",
        lambda *a: scheduled.append(a),
    )

    def fake_model(deps, state, messages, tool_spec, timeout):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_decision",
                    "args": {
                        "decision": "hold",
                        "flow_id": "task-query",
                        "skill": "agent-lark",
                        "intent": "needs more turns",
                        "missing_info": [],
                        "reply": "",
                    },
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        )

    async def fake_amodel(deps, state, messages, tool_spec, timeout):
        # Phase E (local-only): the async router calls
        # ainvoke_router_model; the sync fake above still serves the
        # sync understand_node tests.
        return fake_model(deps, state, messages, tool_spec, timeout)

    monkeypatch.setattr(
        "runtime.router.understand.invoke_router_model", fake_model
    )
    monkeypatch.setattr(
        "runtime.router.understand.ainvoke_router_model", fake_amodel
    )
    body = _route_body()
    body["message"]["text"] = "nhắc tôi về task"
    response = client.post("/router/route", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["action"] == "hold"
    assert data["pending_turns"] == 1
    assert data["flush_in_seconds"] == 20
    assert len(scheduled) == 1
    assert scheduled[0][:2] == (MISSION_ID, "lark-abc123")


# --- flush task ---


def test_flush_empty_pending_returns_empty(monkeypatch):
    redis = FakeRedis()
    monkeypatch.setattr("runtime.router.pending.broker_redis", lambda: redis)
    result = flush_router_pending.apply(
        args=[MISSION_ID, "lark-abc123", None]
    ).get()
    assert result == {"flushed": False, "reason": "empty"}


def test_flush_missing_mission(monkeypatch):
    redis = FakeRedis()
    append_turn(
        MISSION_ID,
        "lark-abc123",
        turn_record(
            kind="held",
            text="nhắc tôi",
            message_id="om_9",
            chat_id="oc_test",
            flow_id="task-remind",
            skill="agent-lark",
            at="2026-11-29T00:00:00+00:00",
        ),
        client=redis,
    )
    monkeypatch.setattr("runtime.router.pending.broker_redis", lambda: redis)
    result = flush_router_pending.apply(
        args=[MISSION_ID, "lark-abc123", None]
    ).get()
    assert result == {"flushed": False, "reason": "mission_not_found"}


def test_flush_creates_one_execution(client, stub_dispatch, monkeypatch):
    _create_mission(client)
    redis = FakeRedis()
    for i, text in enumerate(["nhắc tôi", "về task hôm nay"]):
        append_turn(
            MISSION_ID,
            "lark-abc123",
            turn_record(
                kind="held",
                text=text,
                message_id=f"om_f{i}",
                chat_id="oc_test",
                flow_id="task-remind",
                skill="agent-lark",
                at="2026-11-29T00:00:00+00:00",
            ),
            client=redis,
        )
    monkeypatch.setattr("runtime.router.pending.broker_redis", lambda: redis)
    result = flush_router_pending.apply(
        args=[MISSION_ID, "lark-abc123", None]
    ).get()
    assert result["flushed"] is True
    assert result["execution_id"]
    assert stub_dispatch == [result["execution_id"]]
    # Pending cleared after a successful flush.
    from runtime.router.pending import read_turns

    assert read_turns(MISSION_ID, "lark-abc123", client=redis) == []
    # The execution input merges the turns: newest in message, older in
    # router_prior_turns, flow hint from the last turn.
    from app.core.db import SessionLocal
    from app.models import Execution

    db = SessionLocal()
    try:
        row = db.get(Execution, result["execution_id"])
        assert row is not None
        assert row.input["message"] == "về task hôm nay"
        assert [t["text"] for t in row.input["router_prior_turns"]] == ["nhắc tôi"]
        assert row.input["router_flow"] == "task-remind"
    finally:
        db.close()
