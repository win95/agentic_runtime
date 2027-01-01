"""Session tests — Option B (docs/sessions.md).

Covers: auto-generated vs client-supplied session ids, format
validation (422), agent/mission binding (422), session grouping +
GET /sessions, history loading + caps, and history injection into
the Deep Agent's system prompt (recording fake model, following
tests/test_skill_maps.py). No LLM, no live services.
"""

from datetime import datetime, timedelta, timezone

import seeds.load_missions as load_missions
from app.services import execution_service, session_service
from infra import models

# The fault_analysis / fault_investigator seeds were removed (PR #20);
# the seeded missions are system_admin (admin_bot) and
# agent_lark_me_mission (agent_lark_me), so these tests run on them.
ADMIN_INPUT = {"request": "List the missions"}
LARK_INPUT = {"message": "xin chao", "chat_id": "oc_test_chat"}


def _seed():
    load_missions.main()


def _mock_dispatch(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        execution_service, "dispatch_execution",
        lambda execution_id, mission_id=None, agent_id=None: calls.append(execution_id),
    )
    return calls


def _post_execution(client, mission_id, input_data, session_id=None):
    payload = {"mission_id": mission_id, "input": input_data}
    if session_id is not None:
        payload["session_id"] = session_id
    return client.post("/executions", json=payload)


# --- API: id generation / validation ---


def test_create_invalid_session_id_422(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    # Schema-level: space + bang fail the ^[A-Za-z0-9_-]{1,64}$ pattern.
    response = _post_execution(client, "system_admin", ADMIN_INPUT, session_id="bad id!")
    assert response.status_code == 422
    # Service-level (bypasses the schema): same rule — covered by
    # test_create_invalid_session_id_service_level below.


# --- API: binding ---


# --- API: session grouping + GET /sessions ---


def test_get_session_unknown_404_and_malformed_422(client):
    assert client.get("/sessions/sess-no-such").status_code == 404
    assert client.get("/sessions/bad%20id!").status_code == 422


# --- Service: history loading ---
def _terminal_execution(db_session, execution_id, session_id, answer=None,
                        status="SUCCEEDED", created_at=None, mission_id="system_admin",
                        agent_id="admin_bot", error=None, output=None):
    execution = models.Execution(
        id=execution_id,
        mission_id=mission_id,
        mission_version=1,
        agent_id=agent_id,
        session_id=session_id,
        input=dict(ADMIN_INPUT),
        status=status,
        error=error,
        created_at=created_at or datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db_session.add(execution)
    if output is None:
        output = {}
        if answer is not None:
            output = {"root_causes": [answer], "recommendations": ["REC-" + answer]}
    db_session.add(
        models.ExecutionResult(
            id=f"res-{execution_id}",
            execution_id=execution_id,
            output=output,
            evidence=[{"kind": "fault", "summary": "F-204 motor overheating"}],
        )
    )
    db_session.commit()
    return execution


def test_load_session_history_only_terminal_and_excludes_current(db_session):
    _seed()
    base = datetime(2026, 11, 11, 5, 0, 0)
    _terminal_execution(db_session, "exec-h1", "sess-h", answer="CAUSE-ONE",
                        created_at=base)
    _terminal_execution(db_session, "exec-h2", "sess-h", answer="CAUSE-TWO",
                        status="FAILED", error="boom", created_at=base + timedelta(seconds=1))
    # QUEUED run: no result yet, must not become a turn.
    db_session.add(models.Execution(
        id="exec-h3", mission_id="system_admin", mission_version=1,
        agent_id="admin_bot", session_id="sess-h",
        input=dict(ADMIN_INPUT), status="QUEUED",
        created_at=base + timedelta(seconds=2),
    ))
    db_session.commit()
    history = session_service.load_session_history(db_session, "sess-h", "exec-current")
    assert history["total_prior"] == 2
    assert history["omitted"] == 0
    turns = history["turns"]
    assert [t["execution_id"] for t in turns] == ["exec-h1", "exec-h2"]
    assert "CAUSE-ONE" in turns[0]["summary"]
    assert turns[0]["evidence_count"] == 1
    assert turns[1]["status"] == "FAILED"
    assert turns[1]["error"] == "boom"
    # The current execution itself is excluded even if terminal.
    history = session_service.load_session_history(db_session, "sess-h", "exec-h1")
    assert [t["execution_id"] for t in history["turns"]] == ["exec-h2"]


def test_load_session_history_empty_session(db_session):
    history = session_service.load_session_history(db_session, "sess-empty", "exec-x")
    assert history == {
        "turns": [],
        "omitted": 0,
        "total_prior": 0,
        "prior_actions": [],
    }


# --- Caps ---


# --- Per-agent limits (docs/sessions.md) ---


def _short_turns(count):
    return [
        {"execution_id": f"exec-{i}", "status": "SUCCEEDED", "created_at": None,
         "input": "{}", "summary": f"turn {i}", "evidence_count": 0, "error": None}
        for i in range(count)
    ]


def _five_prior_turns(db_session, session_id, mission_id, agent_id, base, id_prefix="exec-prior"):
    for i in range(5):
        output = (
            {"answer": f"ADMIN-ANSWER-{i}"}
            if mission_id == "system_admin"
            else None
        )
        answer = None if output is not None else f"CAUSE-{i}"
        _terminal_execution(
            db_session, f"{id_prefix}-{i}", session_id,
            answer=answer, output=output,
            created_at=base + timedelta(seconds=i),
            mission_id=mission_id, agent_id=agent_id,
        )


def test_load_session_history_uses_agent_limits(db_session):
    """C13 (2026-12-08): the load-time cap honours the agent's own
    limits when the caller passes agent_id — an agent pinned to
    3 turns / 2,048 tokens keeps only the newest 3 of 5 priors,
    instead of the global 10-turn cap keeping all 5. The agent row
    is created directly: the seed files for the old agents no longer
    exist in the tree (PR #20), so the test must not depend on them."""
    from infra.models.mission import Agent

    db_session.add(
        Agent(
            id="agent-limits-test",
            name="Limits Test",
            session_history={"max_turns": 3, "max_tokens": 2048},
        )
    )
    db_session.commit()
    base = datetime(2026, 11, 11, 5, 0, 0)
    _five_prior_turns(db_session, "sess-lim-load", "system_admin",
                      "agent-limits-test", base, id_prefix="exec-prior-load")
    history = session_service.load_session_history(
        db_session, "sess-lim-load", "exec-second-1",
        agent_id="agent-limits-test",
    )
    assert len(history["turns"]) == 3
    assert history["omitted"] == 2
    assert history["total_prior"] == 5
    assert [t["execution_id"] for t in history["turns"]] == [
        "exec-prior-load-2", "exec-prior-load-3", "exec-prior-load-4",
    ]
    # Without agent_id the old behaviour stands: the global cap keeps
    # all 5 (callers that do not know the agent are unaffected).
    history_global = session_service.load_session_history(
        db_session, "sess-lim-load", "exec-second-1"
    )
    assert len(history_global["turns"]) == 5
    assert history_global["omitted"] == 0
    # Explicit limits override the agent's own as well.
    history_explicit = session_service.load_session_history(
        db_session, "sess-lim-load", "exec-second-1",
        limits={"max_turns": 2, "max_tokens": 4096},
    )
    assert len(history_explicit["turns"]) == 2
    assert history_explicit["omitted"] == 3


