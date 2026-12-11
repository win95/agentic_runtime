"""Router fast_answer turns are recorded in session history (P1).

Local only (NOT pushed, per the no-test-push rule). A turn the router
answers directly (fast_answer / clarify) is written as a SUCCEEDED
Execution with the reply as ``output["answer"]``, so the next turn's
router and agent see it via ``load_session_history``.
"""

import pytest
from langchain_core.messages import AIMessage

from app import models
from app.services import execution_service, session_service

MISSION_ID = "router_fast_history_mission"

MISSION_PAYLOAD = {
    "id": MISSION_ID,
    "name": "Router Fast History Test",
    "version": 1,
    "objective": "Test mission for fast_answer history.",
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


def _create_mission(client):
    response = client.post("/missions", json=MISSION_PAYLOAD)
    assert response.status_code == 201, response.text
    return response


def _get_mission_row(db_session):
    row = (
        db_session.query(models.Mission)
        .filter(models.Mission.id == MISSION_ID)
        .first()
    )
    assert row is not None
    return row


@pytest.fixture
def fake_router_model(monkeypatch):
    """Stub the router's fast-model call."""
    answers: list = []

    def fake_model(deps, state, messages, tool_spec, timeout):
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
    return answers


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


def test_route_fast_answer_records_history(client, db_session, fake_router_model):
    """(a) A fast_answer turn becomes a SUCCEEDED Execution whose
    result carries the reply as output.answer."""
    fake_router_model.append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    _create_mission(client)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "fast_answer"
    assert response.json()["reply"] == "Chào bạn!"
    row = db_session.get(models.Execution, "fast-om_1")
    assert row is not None
    assert row.status == "SUCCEEDED"
    assert row.mission_id == MISSION_ID
    assert row.session_id == "lark-abc123"
    assert row.input["message"] == "chào bot"
    assert row.input["mode"] == "fast_answer"
    assert row.input["message_id"] == "om_1"
    assert row.started_at is not None and row.finished_at is not None
    result = execution_service.get_execution_result(db_session, "fast-om_1")
    assert result is not None
    assert result.output["answer"] == "Chào bạn!"


def test_route_fast_answer_retry_upserts(client, db_session, fake_router_model):
    """(b) Routing the same message_id twice (Lark retry) still leaves
    exactly one Execution and one ExecutionResult row."""
    fake_router_model.append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    fake_router_model.append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    _create_mission(client)
    body = _route_body()
    first = client.post("/router/route", json=body)
    assert first.status_code == 200
    second = client.post("/router/route", json=body)
    assert second.status_code == 200
    rows = (
        db_session.query(models.Execution)
        .filter(models.Execution.id == "fast-om_1")
        .all()
    )
    assert len(rows) == 1
    results = (
        db_session.query(models.ExecutionResult)
        .filter(models.ExecutionResult.execution_id == "fast-om_1")
        .all()
    )
    assert len(results) == 1
    assert results[0].output["answer"] == "Chào bạn!"


def test_fast_answer_turn_visible_in_session_history(
    client, db_session, fake_router_model
):
    """(c) The recorded turn shows up in load_session_history, with the
    reply as its summary and the user message as its input."""
    fake_router_model.append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    _create_mission(client)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200
    history = session_service.load_session_history(
        db_session, "lark-abc123", exclude_execution_id="none"
    )
    ids = [t["execution_id"] for t in history["turns"]]
    assert "fast-om_1" in ids
    turn = next(t for t in history["turns"] if t["execution_id"] == "fast-om_1")
    assert "Chào bạn!" in turn["summary"]
    assert "chào bot" in turn["input"]


def test_route_fast_answer_survives_history_failure(
    client, fake_router_model, monkeypatch
):
    """(d) A history write that raises (simulated DB failure) must not
    break the reply: the route still returns 200 with the answer."""
    fake_router_model.append(
        _decision_message(decision="fast_answer", reply_key="greeting")
    )
    _create_mission(client)

    def _boom(*args, **kwargs):
        raise RuntimeError("DB lỗi giả")

    monkeypatch.setattr(execution_service, "record_fast_answer_turn", _boom)
    response = client.post("/router/route", json=_route_body())
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "fast_answer"
    assert response.json()["reply"] == "Chào bạn!"


def test_record_fast_answer_turn_never_raises(client, db_session, monkeypatch):
    """The helper itself swallows DB errors (best-effort): a failing
    insert returns None instead of raising. The dialect insert is
    mocked (not the session's execute — the db_session fixture uses
    that for its own cleanup)."""
    _create_mission(client)
    mission = _get_mission_row(db_session)

    def _boom_insert(*args, **kwargs):
        raise RuntimeError("DB lỗi giả")

    monkeypatch.setattr(execution_service, "sqlite_insert", _boom_insert)
    result = execution_service.record_fast_answer_turn(
        db_session,
        mission=mission,
        session_id="lark-abc123",
        user_id=None,
        message_id="om_9",
        message_text="chào bot",
        reply="Chào bạn!",
    )
    assert result is None


def test_record_fast_answer_turn_skips_blank_reply(client, db_session):
    """A blank reply is not a turn: nothing is recorded."""
    _create_mission(client)
    mission = _get_mission_row(db_session)
    result = execution_service.record_fast_answer_turn(
        db_session,
        mission=mission,
        session_id="lark-abc123",
        user_id=None,
        message_id="om_9",
        message_text="chào bot",
        reply="   ",
    )
    assert result is None
    assert db_session.query(models.Execution).count() == 0


def test_record_fast_answer_turn_empty_message_id_uses_uuid(client, db_session):
    """No message_id: the id falls back to a uuid (no retry key, so no
    idempotency is lost); the input simply omits message_id."""
    _create_mission(client)
    mission = _get_mission_row(db_session)
    result = execution_service.record_fast_answer_turn(
        db_session,
        mission=mission,
        session_id="lark-abc123",
        user_id=None,
        message_id="",
        message_text="chào bot",
        reply="Chào bạn!",
    )
    assert result is not None
    assert result.startswith("fast-")
    row = db_session.get(models.Execution, result)
    assert row is not None
    assert row.status == "SUCCEEDED"
    assert "message_id" not in row.input
