"""Mission runtime — pha 5 (2026-12-09): active mode beat-driven +
merge todo F12 + tự deactivate sau 5 rounds.

Local only (NOT pushed). No Postgres, no live model, no Lark thật,
no beat thật: SQLite in-memory (conftest), FakeRedis cho lock,
dispatcher fake (set_dispatcher) cho round execution — round chỉ
được tạo (QUEUED) chứ không chạy graph thật. Beat thật, deactivate
sau 5 round thật, refresh 1h thật và merge khi user nhắn cùng lúc
round chạy cần verify live trên máy tran (xem docs/mission-runtime.md
§"Triển khai pha 5").
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import update as sa_update

from app import models
from app.models.mission_runtime import (
    RUNTIME_STATUS_COMPLETED,
    RUNTIME_STATUS_DEACTIVATED,
    RUNTIME_STATUS_EXPIRED,
    MissionRuntimeRow,
)
from app.services import execution_service
from app.services import mission_runtime_service as service
from app.services.mission_runtime_service import runtime_to_dict
from runtime.mission_runtime import (
    ROUND_MODE,
    active_tick_lock_key,
    build_round_input,
    round_target_todo_id,
    setup_items_to_refresh,
)

MISSION_ID = "agent_lark_me_mission"
SESSION_ID = "lark-abc123"

SETUP = ["Việc A", "Việc B", "Việc C"]


class FakeRedis:
    """Minimal Redis stand-in with SET NX EX (lock) semantics."""

    def __init__(self, fail_on_set: bool = False):
        self.store: dict = {}
        self.fail_on_set = fail_on_set

    def get(self, key):
        value = self.store.get(key)
        return value.encode() if isinstance(value, str) else value

    def set(self, key, value, ex=None, nx=False):
        if self.fail_on_set:
            raise ConnectionError("redis down")
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def delete(self, key):
        return 1 if self.store.pop(key, None) is not None else 0


class FakeDispatcher:
    """Capture dispatched execution ids (no broker, no worker)."""

    def __init__(self):
        self.calls: list[str] = []

    def dispatch_execution(self, execution_id, mission_id=None, agent_id=None):
        self.calls.append(execution_id)

    def dispatch_resume(self, execution_id, decision, mission_id=None, agent_id=None):
        self.calls.append(execution_id)


@pytest.fixture()
def dispatcher():
    fake = FakeDispatcher()
    execution_service.set_dispatcher(fake)
    try:
        yield fake
    finally:
        execution_service.set_dispatcher(None)


def _mission_payload():
    return {
        "id": MISSION_ID,
        "name": "Lark",
        "version": 1,
        "objective": "Bot Lark",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "chat_id": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": ["remind_tasks", "sync_membership", "active_round"],
                },
            },
            "anyOf": [{"required": ["message", "chat_id"]}, {"required": ["mode"]}],
        },
        "output_schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
        },
        "execution_config": {
            "mode": "autonomous",
            "agent_id": "agent_lark_me",
            "setup_todos": list(SETUP),
        },
        "capabilities": [],
        "agent_id": "agent_lark_me",
    }


def _make_mission(db_session):
    from app.services import mission_service

    return mission_service.create_mission(db_session, _mission_payload())


def _make_runtime(db_session, *, setup=None, ensure=True):
    row, _ = service.resolve_runtime_for_turn(
        db_session,
        mission_id=MISSION_ID,
        session_id=SESSION_ID,
        setup_todos=list(setup if setup is not None else SETUP),
    )
    if ensure:
        service.ensure_todos(db_session, row, list(setup if setup is not None else SETUP))
    return row


def _set_fields(db_session, row, **values):
    """Core UPDATE with explicit values (bypasses onupdate for datetimes)."""
    db_session.execute(
        sa_update(MissionRuntimeRow).where(MissionRuntimeRow.id == row.id).values(**values)
    )
    db_session.commit()
    db_session.expire_all()


def _set_old(db_session, row, field: str, **delta):
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(**delta)
    _set_fields(db_session, row, **{field: old})


def _executions(db_session):
    db_session.expire_all()
    return db_session.query(models.Execution).all()


def _refresh(db_session, row):
    db_session.expire_all()
    return db_session.get(MissionRuntimeRow, row.id)


# --- Round input (pure) ----------------------------------------------------


def test_round_input_shape():
    runtime = {
        "id": "rt-1",
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "thread_id": f"{SESSION_ID}:{MISSION_ID}",
        "source": "mode",
    }
    data = build_round_input(runtime, chat_id="chat-1")
    assert data["mode"] == ROUND_MODE == "active_round"
    assert data["mission_runtime"]["mission_id"] == MISSION_ID
    assert data["mission_runtime"]["session_id"] == SESSION_ID
    assert data["mission_runtime_id"] == "rt-1"
    assert data["chat_id"] == "chat-1"
    assert "không phải tin nhắn" in data["message"]
    assert "chat_id" not in build_round_input(runtime)


def test_setup_items_to_refresh_never_readds_done():
    existing = [
        {"content": "Việc A", "status": "completed"},
        {"content": "Việc B", "status": "pending"},
        {"content": "Việc C", "status": "pending_approval"},
        {"content": "Việc D", "status": "rejected"},
    ]
    assert setup_items_to_refresh(
        ["Việc A", "Việc B", "Việc C", "Việc D", "Việc MỚI"], existing
    ) == ["Việc MỚI"]


# --- Tick: round -----------------------------------------------------------


def test_tick_round_dispatches_one_execution_in_same_runtime(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    # A prior user turn, so the round recovers the chat to reply in.
    prior, problems = execution_service.create_execution(
        db_session, MISSION_ID, {"message": "hi", "chat_id": "chat-1"}, session_id=SESSION_ID
    )
    assert prior is not None and problems == []

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "round"
    assert outcome["execution_id"] in dispatcher.calls
    assert outcome["rounds_completed"] == 1
    executions = _executions(db_session)
    assert len(executions) == 2
    round_exec = [e for e in executions if e.id == outcome["execution_id"]][0]
    assert round_exec.status == "QUEUED"
    assert round_exec.session_id == SESSION_ID
    assert round_exec.mission_id == MISSION_ID
    assert round_exec.input["mode"] == "active_round"
    assert round_exec.input["mission_runtime"]["mission_id"] == MISSION_ID
    assert round_exec.input["mission_runtime"]["session_id"] == SESSION_ID
    assert round_exec.input["mission_runtime_id"] == row.id
    assert round_exec.input["chat_id"] == "chat-1"
    fresh = _refresh(db_session, row)
    assert fresh.rounds_completed == 1
    assert fresh.is_active is True
    assert fresh.last_tick_at is not None


def test_tick_round_without_prior_chat_has_no_chat_id(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert outcome["action"] == "round"
    round_exec = [e for e in _executions(db_session) if e.id == outcome["execution_id"]][0]
    assert "chat_id" not in (round_exec.input or {})


def test_tick_round_failed_when_mission_missing(db_session):
    row = _make_runtime(db_session)  # no Mission row seeded
    service.activate_runtime(db_session, row.id)
    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert outcome["action"] == "round_failed"
    assert outcome["problems"] == ["__mission_not_found__"]
    assert _refresh(db_session, row).rounds_completed == 0
    assert _executions(db_session) == []


# --- Tick: idle / refresh --------------------------------------------------


def test_tick_idle_when_todos_empty_and_refresh_not_due(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    # All setup done, and the refresh just happened: nothing to do.
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "completed"} for c in SETUP]
    )
    refreshed = service.refresh_todos_from_setup(db_session, row)
    assert refreshed["added"] == []
    last_refresh = _refresh(db_session, row).last_refresh_at

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "idle"
    assert _executions(db_session) == []
    assert dispatcher.calls == []
    fresh = _refresh(db_session, row)
    assert fresh.last_refresh_at == last_refresh  # refresh NOT re-run
    assert fresh.last_tick_at is not None
    assert fresh.rounds_completed == 0


def test_tick_refresh_after_1h_readds_only_unfinished(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "completed"} for c in SETUP]
    )
    # The mission's setup grew after the todos were seeded (a new
    # setup item the runtime has never seen). Flip active directly —
    # activate_runtime would ensure the new item early and hide the
    # refresh under test.
    _set_fields(db_session, row, setup_todos=[*SETUP, "Việc MỚI"], is_active=True)
    _set_old(db_session, row, "last_refresh_at", hours=2)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "refreshed"
    assert outcome["added"] == ["Việc MỚI"]
    assert _executions(db_session) == []
    fresh = _refresh(db_session, row)
    assert fresh.last_refresh_at is not None
    assert [t["content"] for t in service.list_open_todos(db_session, row.id)] == ["Việc MỚI"]


def test_tick_first_refresh_when_never_refreshed(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session, ensure=False)
    db_session.expire_all()
    row = _refresh(db_session, row)
    row.is_active = True
    db_session.commit()
    assert row.last_refresh_at is None

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "refreshed"
    assert outcome["added"] == SETUP
    assert _executions(db_session) == []


def test_tick_setup_exhausted_deactivates_when_all_done(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "completed"} for c in SETUP]
    )
    _set_old(db_session, row, "last_refresh_at", hours=2)
    service.activate_runtime(db_session, row.id)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "setup_exhausted"
    assert _executions(db_session) == []
    fresh = _refresh(db_session, row)
    assert fresh.is_active is False
    assert fresh.status == RUNTIME_STATUS_COMPLETED
    assert fresh.deactivated_reason == "setup_exhausted"


def test_tick_refresh_adds_nothing_but_approval_waits_stays_active(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": c, "status": "completed"} for c in SETUP]
    )
    # An agent proposal waits for a human: the runtime must NOT
    # complete itself while a decision is pending.
    service.add_todo(db_session, row, "Việc ngoài setup", origin="agent")
    _set_old(db_session, row, "last_refresh_at", hours=2)
    service.activate_runtime(db_session, row.id)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "refreshed"
    assert outcome["added"] == []
    assert _refresh(db_session, row).is_active is True


# --- Tick: cap / deactivate ------------------------------------------------


def test_auto_deactivate_after_exactly_5_rounds(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    _set_fields(db_session, row, rounds_completed=4)

    first = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert first["action"] == "round"
    assert first["rounds_completed"] == 5
    assert _refresh(db_session, row).is_active is True  # 5th round still runs

    second = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert second["action"] == "deactivated"
    assert len(_executions(db_session)) == 1  # no 6th round
    fresh = _refresh(db_session, row)
    assert fresh.is_active is False
    assert fresh.status == RUNTIME_STATUS_DEACTIVATED
    assert fresh.deactivated_reason == "max_rounds_reached"


def test_tick_at_cap_deactivates_without_round(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    _set_fields(db_session, row, rounds_completed=5)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "deactivated"
    assert _executions(db_session) == []


def test_tick_unknown_and_inactive(db_session):
    assert service.tick_runtime(db_session, "nope", redis_client=FakeRedis())["action"] == (
        "not_found"
    )
    row = _make_runtime(db_session)
    assert service.tick_runtime(db_session, row.id, redis_client=FakeRedis())["action"] == (
        "inactive"
    )


# --- Tick: expired (F5) ----------------------------------------------------


def test_expired_runtime_does_not_tick(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    _set_old(db_session, row, "updated_at", days=2)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "expired"
    assert _executions(db_session) == []
    fresh = _refresh(db_session, row)
    assert fresh.is_active is False
    assert fresh.status == RUNTIME_STATUS_EXPIRED
    assert fresh.deactivated_reason == "session_expired"


def test_already_expired_row_switches_off(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    _set_fields(db_session, row, status=RUNTIME_STATUS_EXPIRED, is_active=True)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "expired"
    assert _executions(db_session) == []
    assert _refresh(db_session, row).is_active is False


# --- Tick: lock / in-flight ------------------------------------------------


def test_lock_blocks_concurrent_tick(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    redis = FakeRedis()
    redis.set(active_tick_lock_key(row.id), "other-tick", nx=True, ex=360)

    outcome = service.tick_runtime(db_session, row.id, redis_client=redis)

    assert outcome["action"] == "locked"
    assert _executions(db_session) == []
    assert _refresh(db_session, row).rounds_completed == 0
    assert _refresh(db_session, row).last_tick_at is not None


def test_lock_released_after_tick(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    redis = FakeRedis()

    service.tick_runtime(db_session, row.id, redis_client=redis)

    assert active_tick_lock_key(row.id) not in redis.store


def test_lock_unavailable_fails_closed(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis(fail_on_set=True))

    assert outcome["action"] == "lock_unavailable"
    assert _executions(db_session) == []


def test_inflight_round_skips_new_round(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    # A previous round is still QUEUED (worker has not run it yet).
    prior, problems = execution_service.create_execution(
        db_session,
        MISSION_ID,
        build_round_input(runtime_to_dict(row)),
        session_id=SESSION_ID,
    )
    assert prior is not None and problems == []
    assert service.has_inflight_round(db_session, row) is True

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "in_flight"
    assert len(_executions(db_session)) == 1
    assert _refresh(db_session, row).rounds_completed == 0


def test_user_turn_running_does_not_block_round(db_session, dispatcher):
    # F12: a round does NOT wait for a user turn in the same session
    # — only another round blocks it.
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    prior, problems = execution_service.create_execution(
        db_session, MISSION_ID, {"message": "hi", "chat_id": "chat-1"}, session_id=SESSION_ID
    )
    assert prior is not None and problems == []
    assert service.has_inflight_round(db_session, row) is False

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    assert outcome["action"] == "round"


# --- Activate / deactivate (F9, manual) ------------------------------------


def test_activate_deactivate_manual_idempotent(db_session):
    row = _make_runtime(db_session)

    activated, outcome = service.activate_runtime(db_session, row.id)
    assert outcome == "activated"
    assert activated.is_active is True
    assert [t["content"] for t in service.list_open_todos(db_session, row.id)] == SETUP

    _, outcome2 = service.activate_runtime(db_session, row.id)
    assert outcome2 == "already_active"

    _, outcome3 = service.deactivate_runtime(db_session, row.id, "manual test")
    assert outcome3 == "deactivated"
    fresh = _refresh(db_session, row)
    assert fresh.is_active is False
    assert fresh.status == RUNTIME_STATUS_DEACTIVATED
    assert fresh.deactivated_reason == "manual test"

    _, outcome4 = service.deactivate_runtime(db_session, row.id)
    assert outcome4 == "already_inactive"

    assert service.activate_runtime(db_session, "nope") == (None, "not_found")
    assert service.deactivate_runtime(db_session, "nope") == (None, "not_found")


def test_reactivate_after_cap_resets_round_budget(db_session):
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    _set_fields(db_session, row, rounds_completed=5)
    service.deactivate_runtime(db_session, row.id, "max_rounds_reached")

    _, outcome = service.activate_runtime(db_session, row.id)

    assert outcome == "activated"
    fresh = _refresh(db_session, row)
    assert fresh.rounds_completed == 0
    assert fresh.deactivated_reason is None


def test_activate_expired_refused(db_session):
    row = _make_runtime(db_session)
    _set_fields(db_session, row, status=RUNTIME_STATUS_EXPIRED)

    _, outcome = service.activate_runtime(db_session, row.id)

    assert outcome == "expired"
    assert _refresh(db_session, row).is_active is False


def test_list_active_runtimes(db_session):
    row1 = _make_runtime(db_session)
    service.activate_runtime(db_session, row1.id)
    row2, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id="lark-other", setup_todos=SETUP
    )

    active = service.list_active_runtimes(db_session)

    assert [r.id for r in active] == [row1.id]
    assert row2.id not in [r.id for r in active]


# --- Sweep -----------------------------------------------------------------


def test_tick_all_sweeps_active_only(db_session, dispatcher):
    _make_mission(db_session)
    row1 = _make_runtime(db_session)
    service.activate_runtime(db_session, row1.id)
    row2, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id="lark-other", setup_todos=SETUP
    )
    service.ensure_todos(db_session, row2, SETUP)
    service.sync_todos_from_agent(
        db_session, row2, [{"content": c, "status": "completed"} for c in SETUP]
    )
    service.refresh_todos_from_setup(db_session, row2)
    service.activate_runtime(db_session, row2.id)
    row3, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id="lark-third", setup_todos=["Việc X"]
    )

    summary = service.tick_all_active_runtimes(db_session, redis_client=FakeRedis())

    assert summary["ticked"] == 2
    assert len(summary["rounds"]) == 1  # row1 has open todos
    assert summary["idle"] == 1  # row2: empty todos, refresh just happened
    assert summary["failed"] == []
    assert _refresh(db_session, row3).is_active is False


def test_tick_all_survives_one_bad_runtime(db_session, dispatcher):
    _make_mission(db_session)
    row1 = _make_runtime(db_session)
    service.activate_runtime(db_session, row1.id)
    # A second active runtime whose mission does not exist: its tick
    # fails the round (round_failed) but the sweep still ticks row1.
    ghost, _ = service.resolve_runtime_for_turn(
        db_session, mission_id="ghost_mission", session_id="lark-ghost", setup_todos=SETUP
    )
    service.ensure_todos(db_session, ghost, SETUP)
    service.activate_runtime(db_session, ghost.id)

    summary = service.tick_all_active_runtimes(db_session, redis_client=FakeRedis())

    assert summary["ticked"] == 2
    assert len(summary["rounds"]) == 1
    assert len(summary["failed"]) == 1
    assert summary["failed"][0]["runtime_id"] == ghost.id


# --- F12 merge in sync -----------------------------------------------------


def test_merge_round_plus_user_turn_no_clobber(db_session):
    row = _make_runtime(db_session)
    # Round 1 finishes A, starts B, proposes D (outside setup).
    first = service.sync_todos_from_agent(
        db_session,
        row,
        [
            {"content": "Việc A", "status": "completed"},
            {"content": "Việc B", "status": "in_progress"},
            {"content": "Việc D", "status": "pending"},
        ],
    )
    assert [t["content"] for t in first["updated"]] == ["Việc A", "Việc B"]
    assert len(first["pending_approval"]) == 1  # D waits for a human
    # A user turn syncs from a STALE snapshot (it never saw the round's
    # work): A still pending, B still pending, no D at all.
    service.sync_todos_from_agent(
        db_session,
        row,
        [
            {"content": "Việc B", "status": "pending"},
            {"content": "Việc A", "status": "pending"},
        ],
    )
    by_content = {
        t["content"]: t
        for t in (service.todo_to_dict(r) for r in service.list_todos(db_session, row.id))
    }
    assert by_content["Việc A"]["status"] == "completed"  # never downgraded
    assert by_content["Việc B"]["status"] == "in_progress"
    assert by_content["Việc D"]["status"] == "pending_approval"  # decision kept
    assert by_content["Việc C"]["status"] == "pending"
    # The stale turn listed B before A: the agent's order wins.
    assert by_content["Việc B"]["priority"] < by_content["Việc A"]["priority"]


def test_merge_dedups_by_content(db_session):
    row = _make_runtime(db_session)
    service.sync_todos_from_agent(
        db_session,
        row,
        [
            {"content": "Việc A", "status": "completed"},
            {"content": "  Việc A  ", "status": "completed"},
            {"content": "Việc B", "status": "pending"},
        ],
    )
    contents = [
        t["content"]
        for t in (service.todo_to_dict(r) for r in service.list_todos(db_session, row.id))
    ]
    assert contents.count("Việc A") == 1
    assert len(contents) == 3


# --- Admin router ----------------------------------------------------------


def test_admin_router_activate_deactivate(client, db_session):
    row = _make_runtime(db_session)

    resp = client.get("/mission-runtimes/active")
    assert resp.status_code == 200
    assert resp.json() == []

    resp = client.post(f"/mission-runtimes/{row.id}/activate")
    assert resp.status_code == 200
    assert resp.json()["outcome"] == "activated"
    assert resp.json()["runtime"]["is_active"] is True

    resp = client.post(f"/mission-runtimes/{row.id}/activate")
    assert resp.json()["outcome"] == "already_active"

    resp = client.get("/mission-runtimes/active")
    assert [r["id"] for r in resp.json()] == [row.id]

    resp = client.post(f"/mission-runtimes/{row.id}/deactivate", json={"reason": "test"})
    assert resp.status_code == 200
    assert resp.json()["outcome"] == "deactivated"
    assert resp.json()["runtime"]["deactivated_reason"] == "test"

    resp = client.post("/mission-runtimes/nope/activate")
    assert resp.status_code == 404


def test_admin_router_activate_expired_conflict(client, db_session):
    row = _make_runtime(db_session)
    _set_fields(db_session, row, status=RUNTIME_STATUS_EXPIRED)

    resp = client.post(f"/mission-runtimes/{row.id}/activate")
    assert resp.status_code == 409


# --- Beat task (thin wrapper, no Celery) -----------------------------------


def test_beat_task_ticks_active_runtimes(db_session, dispatcher, monkeypatch):
    from app.worker.tasks import tick_active_runtimes
    from runtime.router import pending as pending_store

    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    # No real Redis in tests (broker is memory://): the task builds
    # its lock client through broker_redis, so point that at a fake.
    fake_redis = FakeRedis()
    monkeypatch.setattr(pending_store, "broker_redis", lambda: fake_redis)

    summary = tick_active_runtimes.run()

    assert summary["ticked"] == 1
    assert len(summary["rounds"]) == 1
    assert len(_executions(db_session)) == 1


# --- Config ----------------------------------------------------------------


def test_active_config_defaults():
    from app.config import settings

    assert settings.mission_runtime_active_tick_minutes == 5
    assert settings.mission_runtime_active_refresh_hours == 1
    assert settings.mission_runtime_active_max_runs == 5


# --- Option (b): a SUCCEEDED round closes the todo it targeted ---------------


def _round_exec(db_session, outcome):
    return [e for e in _executions(db_session) if e.id == outcome["execution_id"]][0]


def _todo(db_session, row, content):
    db_session.expire_all()
    return [t for t in service.list_todos(db_session, row.id) if t.content == content][0]


def test_round_input_carries_target_todo_id_and_names_it():
    runtime = {
        "id": "rt-1",
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "thread_id": f"{SESSION_ID}:{MISSION_ID}",
        "source": "mode",
    }
    data = build_round_input(runtime, target_todo={"id": 7, "content": "Việc A"})
    assert data["target_todo_id"] == 7
    assert "#7" in data["message"] and "Việc A" in data["message"]
    assert round_target_todo_id(data) == 7
    # No target / unusable id -> no key: such a round closes nothing.
    for bad in (None, {"content": "Việc A"}, {"id": "7", "content": "x"}, {"id": True, "content": "x"}):
        assert "target_todo_id" not in build_round_input(runtime, target_todo=bad)
    assert round_target_todo_id({"mode": "remind_tasks", "target_todo_id": 7}) is None
    assert round_target_todo_id({"mode": ROUND_MODE, "target_todo_id": "7"}) is None


def test_tick_round_targets_first_open_todo(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())

    first = _todo(db_session, row, SETUP[0])
    assert _round_exec(db_session, outcome).input["target_todo_id"] == first.id
    assert SETUP[0] in _round_exec(db_session, outcome).input["message"]


def test_complete_round_todo_is_idempotent_and_scoped(db_session):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    other = _make_runtime(db_session, setup=["Việc Z"], ensure=True)  # same session -> same row
    target = _todo(db_session, row, SETUP[0])

    assert service.complete_round_todo(db_session, row.id, target.id) == "completed"
    assert _todo(db_session, row, SETUP[0]).status == "completed"
    # Second call (redelivery / the agent already closed it): no change.
    assert service.complete_round_todo(db_session, row.id, target.id) == "already_done"
    assert _todo(db_session, row, SETUP[0]).status == "completed"
    # Unknown id, wrong runtime, missing args.
    assert service.complete_round_todo(db_session, row.id, 99999) == "not_found"
    assert service.complete_round_todo(db_session, "other-runtime", target.id) == "not_found"
    assert service.complete_round_todo(db_session, row.id, None) == "not_found"
    assert other.id == row.id


def test_complete_round_todo_never_touches_approval_rows(db_session):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.sync_todos_from_agent(
        db_session, row, [{"content": "Ngoài setup", "status": "pending"}]
    )
    waiting = _todo(db_session, row, "Ngoài setup")
    assert waiting.status == "pending_approval"
    assert service.complete_round_todo(db_session, row.id, waiting.id) == "not_open"
    assert _todo(db_session, row, "Ngoài setup").status == "pending_approval"


def test_round_todo_closes_only_when_round_succeeded(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    execution = _round_exec(db_session, outcome)

    for status in ("FAILED", "INTERRUPTED", "CANCELLED"):
        assert service.complete_round_todo_for_execution(db_session, execution, status) is None
        assert _todo(db_session, row, SETUP[0]).status == "pending"
    assert (
        service.complete_round_todo_for_execution(db_session, execution, "SUCCEEDED")
        == "completed"
    )
    assert _todo(db_session, row, SETUP[0]).status == "completed"
    # Redelivered success: idempotent.
    assert (
        service.complete_round_todo_for_execution(db_session, execution, "SUCCEEDED")
        == "already_done"
    )


def test_user_turn_and_scheduled_run_close_no_todo(db_session):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    first = _todo(db_session, row, SETUP[0])
    for payload in (
        {"message": "hi", "chat_id": "c1", "target_todo_id": first.id},  # user turn
        {"mode": "remind_tasks", "target_todo_id": first.id},  # scheduled run
    ):
        execution, _ = execution_service.create_execution(
            db_session, MISSION_ID, payload, session_id=SESSION_ID
        )
        assert service.complete_round_todo_for_execution(db_session, execution, "SUCCEEDED") is None
    assert _todo(db_session, row, SETUP[0]).status == "pending"


def test_rounds_close_their_todos_then_refresh_exhausts_naturally(db_session, dispatcher):
    """No manual closing: each SUCCEEDED round closes its target, the
    list empties, then the refresh finds nothing new -> setup_exhausted."""
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    targets = []
    for _ in SETUP:
        outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
        assert outcome["action"] == "round"
        execution = _round_exec(db_session, outcome)
        targets.append(execution.input["target_todo_id"])
        # The round finishes: the earlier round's execution is no longer in flight.
        execution.status = "SUCCEEDED"
        db_session.commit()
        assert service.complete_round_todo_for_execution(db_session, execution, "SUCCEEDED") == "completed"
    assert len(set(targets)) == len(SETUP)  # each round worked a DIFFERENT todo
    assert service.list_open_todos(db_session, row.id) == []

    outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert outcome["action"] == "setup_exhausted"
    assert _refresh(db_session, row).deactivated_reason == "setup_exhausted"


def test_failed_round_leaves_todo_open_and_next_round_retargets_it(db_session, dispatcher):
    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)
    first = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    execution = _round_exec(db_session, first)
    execution.status = "FAILED"
    db_session.commit()
    assert service.complete_round_todo_for_execution(db_session, execution, "FAILED") is None

    second = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
    assert (
        _round_exec(db_session, second).input["target_todo_id"]
        == execution.input["target_todo_id"]
    )


def test_worker_closes_target_todo_only_for_succeeded_round(db_session, dispatcher, monkeypatch):
    """run_execution end to end with a canned graph result (no LLM)."""
    from app.worker.tasks import run_execution

    _make_mission(db_session)
    row = _make_runtime(db_session)
    service.activate_runtime(db_session, row.id)

    def _run_round(canned_status):
        outcome = service.tick_runtime(db_session, row.id, redis_client=FakeRedis())
        assert outcome["action"] == "round"

        async def _fake(*a, **k):
            return {
                "status": canned_status,
                "result": {"answer": "ok"},
                "evidence": [],
                "errors": [] if canned_status == "SUCCEEDED" else ["boom"],
                "notes": [],
            }

        monkeypatch.setattr("runtime.mission_graph.run_mission_async", _fake)
        run_execution.apply(args=[outcome["execution_id"]]).get()
        db_session.expire_all()

    _run_round("FAILED")
    assert _todo(db_session, row, SETUP[0]).status == "pending"
    _run_round("SUCCEEDED")
    assert _todo(db_session, row, SETUP[0]).status == "completed"
    assert _todo(db_session, row, SETUP[1]).status == "pending"
