"""Session tests — Option B (docs/sessions.md).

Covers: auto-generated vs client-supplied session ids, format
validation (422), agent/mission binding (422), session grouping +
GET /sessions, history loading + caps, and history injection into
the Deep Agent's system prompt (recording fake model, following
tests/test_skill_maps.py). No LLM, no live services.
"""

from datetime import datetime, timedelta, timezone

import runtime.deep_agent as deep_agent_module
import seeds.load_missions as load_missions
from app import models
from app.services import execution_service, mission_service, session_service
from runtime.mission_graph import run_mission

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
def test_create_auto_generates_session_id(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    response = _post_execution(client, "system_admin", ADMIN_INPUT)
    assert response.status_code == 202
    body = response.json()
    assert body["session_id"].startswith("sess_")
    assert len(body["session_id"]) == len("sess_") + 12


def test_create_client_supplied_session_id_accepted(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    response = _post_execution(
        client, "system_admin", ADMIN_INPUT, session_id="sess-client-1"
    )
    assert response.status_code == 202
    assert response.json()["session_id"] == "sess-client-1"


def test_create_invalid_session_id_422(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    # Schema-level: space + bang fail the ^[A-Za-z0-9_-]{1,64}$ pattern.
    response = _post_execution(client, "system_admin", ADMIN_INPUT, session_id="bad id!")
    assert response.status_code == 422
    # Service-level (bypasses the schema): same rule — covered by
    # test_create_invalid_session_id_service_level below.


def test_create_invalid_session_id_service_level(db_session):
    _seed()
    mission = mission_service.get_mission(db_session, "system_admin")
    assert mission is not None
    execution, problems = execution_service.create_execution(
        db_session, "system_admin", dict(ADMIN_INPUT), session_id="bad id!"
    )
    assert execution is None
    assert problems == ["field 'session_id' must match ^[A-Za-z0-9_-]{1,64}$"]


# --- API: binding ---
def test_same_session_different_agent_or_mission_422(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    first = _post_execution(
        client, "system_admin", ADMIN_INPUT, session_id="sess-bind-1"
    )
    assert first.status_code == 202
    # Same session, different mission (and agent): rejected.
    response = _post_execution(
        client, "agent_lark_me_mission", LARK_INPUT, session_id="sess-bind-1"
    )
    assert response.status_code == 422
    assert "session 'sess-bind-1' belongs to mission 'system_admin'" in response.text
    # Same session, same mission: accepted.
    second = _post_execution(
        client, "system_admin", ADMIN_INPUT, session_id="sess-bind-1"
    )
    assert second.status_code == 202


# --- API: session grouping + GET /sessions ---
def test_get_session_summary_and_executions(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    for _ in range(2):
        assert (
            _post_execution(
                client, "system_admin", ADMIN_INPUT, session_id="sess-group-1"
            ).status_code
            == 202
        )
    response = client.get("/sessions/sess-group-1")
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "sess-group-1"
    assert body["agent_id"] == "admin_bot"
    assert body["mission_id"] == "system_admin"
    assert body["execution_count"] == 2
    assert len(body["executions"]) == 2
    # Oldest first (conversation order).
    created = [e["created_at"] for e in body["executions"]]
    assert created == sorted(created)
    assert all(e["session_id"] == "sess-group-1" for e in body["executions"])


def test_get_session_unknown_404_and_malformed_422(client):
    assert client.get("/sessions/sess-no-such").status_code == 404
    assert client.get("/sessions/bad%20id!").status_code == 422


def test_list_executions_session_filter(client, monkeypatch):
    _seed()
    _mock_dispatch(monkeypatch)
    _post_execution(client, "system_admin", ADMIN_INPUT, session_id="sess-f-1")
    _post_execution(client, "system_admin", ADMIN_INPUT, session_id="sess-f-2")
    _post_execution(client, "system_admin", ADMIN_INPUT, session_id="sess-f-1")
    response = client.get("/executions?session_id=sess-f-1")
    assert response.status_code == 200
    ids = [e["session_id"] for e in response.json()]
    assert ids == ["sess-f-1", "sess-f-1"]
    assert client.get("/executions?session_id=sess-nope").json() == []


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


# --- Graph: injection into the Deep Agent's system prompt ---
def _run_with_recording_fake(db_session, monkeypatch, mission_dict, history, session_id,
                             input_data=None):
    seen: dict = {}

    def fake_build(tools, system_prompt=None, skills=None, model_config=None,
                   middleware=None, backend=None):
        seen["system_prompt"] = system_prompt
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None,
                 skill_maps=None):
        return {
            "summary": "Done.",
            "evidence": [
                {"source": "deep_agent", "kind": "summary", "summary": "Done.", "stub": False}
            ],
            "actions_taken": [],
            "errors": [],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)
    monkeypatch.setattr(
        "runtime.long_term_memory.past_context_block",
        lambda _sid, _q, history_block="", shown_execution_ids=None: history_block,
    )

    # deep_agent_node calls the async twin (Phase D); stub it the same
    # way so only the session-history block reaches the prompt.
    async def _no_ltm(_sid, _q, *, history_block="", shown_execution_ids=None, **_kw):
        return history_block

    monkeypatch.setattr("runtime.long_term_memory.apast_context_block", _no_ltm)
    final = run_mission(
        mission_dict,
        dict(input_data) if input_data is not None else dict(ADMIN_INPUT),
        "exec-second-1",
        session_history=history,
        session_id=session_id,
    )
    return final, seen


def test_history_injection_prior_answer_reaches_system_prompt(db_session, monkeypatch):
    _seed()
    _terminal_execution(db_session, "exec-first-1", "sess-inject",
                        answer="MOTOR-OVERHEAT-XYZ",
                        created_at=datetime(2026, 11, 11, 5, 0, 0))
    history = session_service.load_session_history(
        db_session, "sess-inject", "exec-second-1"
    )
    assert len(history["turns"]) == 1
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    # Autonomous mode guarantees deep_agent_node runs.
    mission_dict["execution"]["mode"] = "autonomous"
    final, seen = _run_with_recording_fake(
        db_session, monkeypatch, mission_dict, history, "sess-inject"
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    system_prompt = seen["system_prompt"] or ""
    assert "MOTOR-OVERHEAT-XYZ" in system_prompt
    assert "REC-MOTOR-OVERHEAT-XYZ" in system_prompt
    assert "Session history: 1 prior turn(s)" in system_prompt
    assert "<data source=\"session_history\"" in system_prompt
    assert any("Session history: 1 prior turn(s)" in n for n in final["notes"])


def test_fresh_session_no_history_block(db_session, monkeypatch):
    _seed()
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    mission_dict["execution"]["mode"] = "autonomous"
    final, seen = _run_with_recording_fake(
        db_session, monkeypatch, mission_dict, None, None
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    # No history block was rendered: the prompt paragraph mentions
    # session history in general, but no prior-turn block is present.
    assert "<data source=\"session_history\"" not in (seen["system_prompt"] or "")
    assert "prior turn(s)" not in (seen["system_prompt"] or "")
    assert not any("Session history:" in n for n in final["notes"])


def test_history_injection_pinned_version_prompt(db_session, monkeypatch):
    """The history block also reaches the agent when an AgentVersion
    pins the prompt (the version branch, not just the default one)."""
    _seed()
    _terminal_execution(db_session, "exec-first-2", "sess-inject-v",
                        answer="MOTOR-OVERHEAT-XYZ",
                        created_at=datetime(2026, 11, 11, 5, 0, 0))
    history = session_service.load_session_history(
        db_session, "sess-inject-v", "exec-second-2"
    )
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    mission_dict["execution"]["mode"] = "autonomous"
    # Seed an active agent version so deep_agent_node takes the
    # pinned-prompt branch.
    from app.services import agent_version_service

    agent_version_service.create_version(
        db_session,
        "admin_bot",
        source="test",
        prompt_text="PINNED-PROMPT-MARKER",
    )
    final, seen = _run_with_recording_fake(
        db_session, monkeypatch, mission_dict, history, "sess-inject-v"
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    system_prompt = seen["system_prompt"] or ""
    assert "PINNED-PROMPT-MARKER" in system_prompt
    assert "MOTOR-OVERHEAT-XYZ" in system_prompt


# --- Per-agent limits (docs/sessions.md) ---


def test_seed_agent_session_history_and_prompt():
    base = load_missions.BASE / "agents"
    for lark_agent in ("agent_lark_me", "agent_lark_worker"):
        lark = load_missions.load_agent_file(base / f"{lark_agent}.yaml")
        assert lark["session_history"] == {"max_turns": 10, "max_tokens": 4096}
    admin = load_missions.load_agent_file(base / "admin_bot.yaml")
    assert admin["session_history"] == {"max_turns": 10, "max_tokens": 4096}
    assert "Session history:" in admin["system_prompt"]
    assert "Do not repeat completed work without need" in admin["system_prompt"]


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


def test_history_injection_uses_agent_limits(db_session, monkeypatch):
    _seed()
    base = datetime(2026, 11, 11, 5, 0, 0)
    # An agent pinned to 3 turns / 2,048 tokens — 5 priors, newest 3
    # shown. The row is created directly (the old fault_investigator
    # seed is gone, PR #20) and the system_admin mission is pointed at it.
    db_session.add(
        models.Agent(
            id="agent-limits-inject",
            name="Limits Inject Test",
            session_history={"max_turns": 3, "max_tokens": 2048},
        )
    )
    db_session.commit()
    _five_prior_turns(db_session, "sess-lim-f", "system_admin", "agent-limits-inject", base,
                      id_prefix="exec-prior-f")
    history = session_service.load_session_history(db_session, "sess-lim-f", "exec-second-1")
    assert len(history["turns"]) == 5  # load-time cap is the global one
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    mission_dict["execution"]["mode"] = "autonomous"
    mission_dict["agent_id"] = "agent-limits-inject"
    final, seen = _run_with_recording_fake(
        db_session, monkeypatch, mission_dict, history, "sess-lim-f"
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    system_prompt = seen["system_prompt"] or ""
    for i in (2, 3, 4):
        assert f"exec-prior-f-{i}" in system_prompt
    for i in (0, 1):
        assert f"exec-prior-f-{i}" not in system_prompt
    assert "limited to 3 turn(s) / 2,048 tokens for agent agent-limits-inject" in system_prompt
    assert any("Session history: 3 prior turn(s) (2 earlier omitted)" in n for n in final["notes"])
    # admin_bot: 10 turns / 4,096 tokens — all 5 priors shown.
    _five_prior_turns(db_session, "sess-lim-a", "system_admin", "admin_bot", base,
                      id_prefix="exec-prior-a")
    history = session_service.load_session_history(db_session, "sess-lim-a", "exec-second-1")
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    final, seen = _run_with_recording_fake(
        db_session, monkeypatch, mission_dict, history, "sess-lim-a",
        input_data=dict(ADMIN_INPUT),
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    system_prompt = seen["system_prompt"] or ""
    for i in range(5):
        assert f"exec-prior-a-{i}" in system_prompt
    assert "limited to 10 turn(s) / 4,096 tokens for agent admin_bot" in system_prompt
    assert any("Session history: 5 prior turn(s)" in n for n in final["notes"])


def test_load_session_history_uses_agent_limits(db_session):
    """C13 (2026-12-08): the load-time cap honours the agent's own
    limits when the caller passes agent_id — an agent pinned to
    3 turns / 2,048 tokens keeps only the newest 3 of 5 priors,
    instead of the global 10-turn cap keeping all 5. The agent row
    is created directly: the seed files for the old agents no longer
    exist in the tree (PR #20), so the test must not depend on them."""
    from app.models.mission import Agent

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


def test_version_snapshot_carries_session_limits(db_session):
    _seed()
    from app.services import agent_version_service

    lark_version, created = agent_version_service.create_version(
        db_session, "agent_lark_me", source="test"
    )
    assert created is False  # seed already snapshotted the same config
    assert lark_version.session_history == {"max_turns": 10, "max_tokens": 4096}
    admin_version, _ = agent_version_service.create_version(
        db_session, "admin_bot", source="test"
    )
    assert admin_version.session_history == {"max_turns": 10, "max_tokens": 4096}
    # Changing the limits on the live row creates a new version on
    # re-seed (limits are part of the snapshot equality check).
    agent = db_session.get(models.Agent, "agent_lark_me")
    agent.session_history = {"max_turns": 5, "max_tokens": 3000}
    db_session.commit()
    new_version, created = agent_version_service.ensure_version_for_agent(
        db_session, "agent_lark_me", source="test"
    )
    assert created is True
    assert new_version.version == lark_version.version + 1
    assert new_version.session_history == {"max_turns": 5, "max_tokens": 3000}
    # Re-seeding the unchanged config creates nothing.
    same_version, created = agent_version_service.ensure_version_for_agent(
        db_session, "agent_lark_me", source="test"
    )
    assert created is False
    assert same_version.version == new_version.version
