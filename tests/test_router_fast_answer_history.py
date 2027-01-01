"""Router fast_answer turns are recorded in session history (P1).

Local only (NOT pushed, per the no-test-push rule). A turn the router
answers directly (fast_answer / clarify) is written as a SUCCEEDED
Execution with the reply as ``output["answer"]``, so the next turn's
router and agent see it via ``load_session_history``.
"""

from langchain_core.messages import AIMessage

from app.services import execution_service
from infra import models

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
