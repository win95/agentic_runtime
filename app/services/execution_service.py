"""Execution service — create an Execution and dispatch it to Celery.

The API only validates, persists the Execution record and enqueues the
execution id. It never runs the agent itself (HTTP lifecycle != agent
lifecycle). The worker (app/worker/tasks.py) does the actual run.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app import models
from app.services import mission_service
from runtime.security import (
    is_valid_session_id,
    sanitize_input_value,
    validate_execution_input_data,
)

logger = logging.getLogger(__name__)


def new_execution_id() -> str:
    return f"exec_{uuid.uuid4().hex[:12]}"


def validate_execution_input(mission: models.Mission, input_data: dict) -> list[str]:
    """Validate one execution input (Layer 1 of the prompt-injection
    defense). Returns a list of problems (empty = valid): missing
    required fields, oversized input, overlong string fields, an
    ``asset_id`` outside the allowlist, or malformed/out-of-order dates.
    """
    mission_dict = {
        "input_schema": mission.input_schema or {},
    }
    return validate_execution_input_data(mission_dict, input_data)


# Queue routing per mission (tách worker theo agent): chỉ agent_lark_me
# có queue riêng; mission không có trong map chạy trên queue mặc định.
# Một chỗ duy nhất — worker-lark consume queue "lark", worker chung
# consume queue "celery" (xem docs/worker-per-agent.md).
DEFAULT_QUEUE = "celery"
MISSION_QUEUE_MAP: dict[str, str] = {"agent_lark_me_mission": "lark"}


def queue_for_mission(mission_id: str | None) -> str:
    """Celery queue for a mission id (None / unknown -> default queue)."""
    if not mission_id:
        return DEFAULT_QUEUE
    return MISSION_QUEUE_MAP.get(mission_id, DEFAULT_QUEUE)


def dispatch_execution(execution_id: str, mission_id: str | None = None) -> None:
    """Enqueue only the execution id, on the queue for its mission.
    Imported lazily so the API process does not need a live broker at
    import time. Tests monkeypatch this function to assert the dispatch
    without a broker."""
    from app.worker.tasks import run_execution

    run_execution.apply_async(
        args=[execution_id], queue=queue_for_mission(mission_id)
    )


def dispatch_resume(
    execution_id: str, decision: str, mission_id: str | None = None
) -> None:
    """Enqueue a resume of an INTERRUPTED execution with a human decision
    (docs/interrupt.md). Same lazy-import pattern as dispatch_execution:
    tests monkeypatch this function to assert the dispatch without a broker.
    """
    from app.worker.tasks import run_execution

    run_execution.apply_async(
        args=[execution_id],
        kwargs={"resume_decision": decision},
        queue=queue_for_mission(mission_id),
    )


def create_execution(
    db: Session,
    mission_id: str,
    input_data: dict,
    session_id: str | None = None,
    user_id: str | None = None,
) -> tuple[models.Execution | None, list[str]]:
    """Create a QUEUED execution. Returns (execution, problems).

    If the mission does not exist, returns (None, ["__mission_not_found__"]).
    If the input fails Layer 1 validation, returns (None, problems).
    Control characters are stripped from the stored input before it is
    persisted or handed to the agent.

    Sessions (Option B, docs/sessions.md): ``session_id`` is optional
    and client-supplied — omitted means a fresh ``sess_`` id is
    generated, so the run gets its own one-turn session and behaves
    exactly as before. A supplied id must match the session allowlist,
    and the session must not already belong to a different agent or
    mission (the first execution in a session binds both).
    """
    mission = mission_service.resolve_mission(db, mission_id)
    if mission is None:
        return None, ["__mission_not_found__"]
    input_data = sanitize_input_value(input_data)
    problems = validate_execution_input(mission, input_data)
    if problems:
        return None, problems
    if session_id is not None and not is_valid_session_id(session_id):
        return None, ["field 'session_id' must match ^[A-Za-z0-9_-]{1,64}$"]
    if session_id is None:
        from app.services import session_service

        session_id = session_service.new_session_id()
    else:
        from app.services import session_service

        binding_problem = session_service.check_session_binding(
            db, session_id, mission.id, mission.agent_id
        )
        if binding_problem is not None:
            return None, [binding_problem]
        ownership_problem = session_service.check_session_ownership(
            db, session_id, user_id
        )
        if ownership_problem is not None:
            return None, [ownership_problem]

    execution = models.Execution(
        id=new_execution_id(),
        mission_id=mission.id,
        mission_version=mission.version,
        agent_id=mission.agent_id,
        session_id=session_id,
        user_id=user_id,
        input=input_data,
        status="QUEUED",
    )
    db.add(execution)
    db.commit()
    db.refresh(execution)

    try:
        dispatch_execution(execution.id, mission.id)
    except Exception as exc:  # broker down etc. — do not leave a stuck QUEUED row
        execution.status = "FAILED"
        execution.error = f"dispatch failed: {exc}"
        execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()
        raise
    return execution, []


def record_fast_answer_turn(
    db: Session,
    *,
    mission: models.Mission,
    session_id: str,
    user_id: str | None,
    message_id: str | None,
    message_text: str,
    reply: str,
    chat_id: str | None = None,
) -> str | None:
    """Record one router fast_answer/clarify turn as a terminal Execution.

    Session history is built only from terminal Execution rows
    (``session_service.load_session_history``), so a turn the router
    answers directly would otherwise be invisible to the next turn's
    router and agent. This writes it as a SUCCEEDED execution whose
    result is ``{"answer": <reply>}``, so ``summarize_turn`` picks it
    up like any other turn. No dispatch, no Celery task — the turn is
    already answered; this is only the history record.

    Best-effort and fail-open: any failure is logged and swallowed and
    the function returns None — a history write must never break a
    reply. The row id is deterministic (``fast-<message_id>``) so a
    Lark retry of the same message upserts the same row instead of
    duplicating the turn. With no message_id the id falls back to a
    uuid (retry idempotency is then lost, but there is no retry key
    either). A blank reply is not a turn and is skipped.
    """
    if not (reply or "").strip():
        # A fast_answer with no reply text is not a turn worth
        # remembering (e.g. an empty clarify); skip silently.
        return None
    try:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        message_id = (message_id or "").strip()
        execution_id = (
            f"fast-{message_id}" if message_id else f"fast-{uuid.uuid4().hex[:12]}"
        )
        input_data: dict = {"message": message_text, "mode": "fast_answer"}
        if message_id:
            input_data["message_id"] = message_id
        if chat_id:
            input_data["chat_id"] = chat_id
        # One upsert dialect per backend (Postgres live, SQLite in
        # tests); both spell ON CONFLICT DO UPDATE the same way.
        dialect_insert = (
            pg_insert
            if db.get_bind().dialect.name == "postgresql"
            else sqlite_insert
        )
        db.execute(
            dialect_insert(models.Execution)
            .values(
                id=execution_id,
                mission_id=mission.id,
                mission_version=mission.version,
                agent_id=mission.agent_id,
                session_id=session_id,
                user_id=user_id,
                input=input_data,
                status="SUCCEEDED",
                started_at=now,
                finished_at=now,
            )
            .on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "input": input_data,
                    "status": "SUCCEEDED",
                    "error": None,
                    "started_at": now,
                    "finished_at": now,
                    "updated_at": now,
                },
            )
        )
        db.execute(
            dialect_insert(models.ExecutionResult)
            .values(
                id=f"res_{uuid.uuid4().hex[:12]}",
                execution_id=execution_id,
                output={"answer": reply},
                evidence=[],
            )
            .on_conflict_do_update(
                index_elements=["execution_id"],
                set_={"output": {"answer": reply}, "evidence": []},
            )
        )
        db.commit()
        return execution_id
    except Exception as exc:  # noqa: BLE001 — best-effort history, never raise
        logger.warning("Could not record fast_answer turn: %s", exc)
        try:
            db.rollback()
        except Exception:  # noqa: BLE001 — rollback itself is best-effort
            pass
        return None


def get_execution(db: Session, execution_id: str) -> models.Execution | None:
    return db.get(models.Execution, execution_id)


def try_claim_execution(db: Session, execution_id: str) -> models.Execution | None:
    """Atomically move QUEUED -> RUNNING. Returns row when this worker claimed it."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = (
        db.query(models.Execution)
        .filter(
            models.Execution.id == execution_id,
            models.Execution.status == "QUEUED",
        )
        .update(
            {
                "status": "RUNNING",
                "started_at": now,
                "updated_at": now,
            },
            synchronize_session=False,
        )
    )
    if rows != 1:
        db.rollback()
        return None
    db.commit()
    return db.get(models.Execution, execution_id)


def execution_stale_threshold_seconds() -> int:
    """RUNNING reclaim must be below Celery visibility_timeout (P4/B2)."""
    from app.config import settings

    vis = settings.resolved_celery_visibility_timeout
    stale = settings.execution_stale_running_seconds
    if stale >= vis:
        return max(60, vis - 120)
    return stale


def execution_is_stale(execution: models.Execution) -> bool:
    if execution.status != "RUNNING" or execution.started_at is None:
        return False
    age = datetime.now(timezone.utc).replace(tzinfo=None) - execution.started_at
    return age.total_seconds() > execution_stale_threshold_seconds()


def reap_stale_running_executions(db: Session, *, limit: int = 50) -> dict:
    """Mark long-stuck RUNNING rows FAILED so operators can inspect and re-dispatch."""
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
        seconds=execution_stale_threshold_seconds()
    )
    rows = (
        db.query(models.Execution)
        .filter(
            models.Execution.status == "RUNNING",
            models.Execution.started_at.isnot(None),
            models.Execution.started_at < cutoff,
        )
        .order_by(models.Execution.started_at.asc())
        .limit(limit)
        .all()
    )
    reaped = 0
    for row in rows:
        row.status = "FAILED"
        row.error = "stale RUNNING — worker did not finish (reaped)"
        row.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        reaped += 1
    if reaped:
        db.commit()
    return {"reaped": reaped}


def list_executions(
    db: Session,
    limit: int = 50,
    session_id: str | None = None,
    user_id: str | None = None,
) -> list[models.Execution]:
    """Executions, newest first. ``session_id`` narrows to one session
    (a filter, not an identifier — an unknown id just matches nothing).
    ``user_id`` narrows to one user's runs; callers pass it only for a
    JWT user, so a user never sees another user's executions.
    """
    query = db.query(models.Execution)
    if session_id is not None:
        query = query.filter(models.Execution.session_id == session_id)
    if user_id is not None:
        query = query.filter(models.Execution.user_id == user_id)
    return query.order_by(models.Execution.created_at.desc()).limit(limit).all()


def cancel_execution(db: Session, execution_id: str) -> models.Execution | None:
    """Mark QUEUED/RUNNING as CANCELLED. A running worker checks this flag
    before starting and after finishing, and will not overwrite the result
    of a cancelled execution."""
    execution = db.get(models.Execution, execution_id)
    if execution is None:
        return None
    if execution.status in ("QUEUED", "RUNNING"):
        execution.status = "CANCELLED"
        execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()
        db.refresh(execution)
        # SSE lifecycle event (A.2): a listening client learns at once
        # that the run was cancelled. Publishing never raises.
        from runtime.events import publish_execution_event

        publish_execution_event(execution.id, "status", status="CANCELLED")
    return execution


def get_execution_result(db: Session, execution_id: str) -> models.ExecutionResult | None:
    return (
        db.query(models.ExecutionResult)
        .filter(models.ExecutionResult.execution_id == execution_id)
        .first()
    )
