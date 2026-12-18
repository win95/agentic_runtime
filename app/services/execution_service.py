"""Execution service — create an Execution and dispatch it to Celery."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.execution import Execution, ExecutionResult
from app.models.mission import Mission
from app.repositories.async_execution_repository import (
    AsyncExecutionRepository,
    AsyncExecutionResultRepository,
)
from app.services import mission_service
from app.services._sync_compat import run_sync_service
from runtime.security import (
    is_valid_session_id,
    sanitize_input_value,
    validate_execution_input_data,
)

logger = logging.getLogger(__name__)


def new_execution_id() -> str:
    return f"exec_{uuid.uuid4().hex[:12]}"


def validate_execution_input(mission: Mission, input_data: dict) -> list[str]:
    """Validate one execution input (Layer 1 of the prompt-injection"""
    mission_dict = {
        "input_schema": mission.input_schema or {},
    }
    return validate_execution_input_data(mission_dict, input_data)


# Queue routing per mission (tách worker theo agent): chỉ agent_lark_me
# có queue riêng; mission không có trong map chạy trên queue mặc định.
# Một chỗ duy nhất — worker-lark consume queue "lark", worker chung
# consume queue "celery" (xem docs/worker-per-agent.md).
DEFAULT_QUEUE = "celery"
# A worker is split per AGENT: worker-lark is the only worker with the
# Lark app credentials and LARK_MCP_SERVER_URL (Base / Task read tools),
# so every mission run by agent_lark_me (chat mission, mission-runtime
# missions, ...) must land on its queue. MISSION_QUEUE_MAP stays as an
# explicit per-mission override (checked first, backward compatible).
# agent_manager_crm (Lark CRM bot, 2026-12-11) answers in Lark too, so
# it needs the same worker: Lark credentials + lark_reply_message.
AGENT_QUEUE_MAP: dict[str, str] = {
    "agent_lark_me": "lark",
    "agent_manager_crm": "lark",
}
MISSION_QUEUE_MAP: dict[str, str] = {
    "agent_lark_me_mission": "lark",
    "agent_manager_crm_mission": "lark",
}


def queue_for_mission(mission_id: str | None, agent_id: str | None = None) -> str:
    """Celery queue for a mission (mission override, then its agent, else default)."""
    if mission_id and mission_id in MISSION_QUEUE_MAP:
        return MISSION_QUEUE_MAP[mission_id]
    if agent_id and agent_id in AGENT_QUEUE_MAP:
        return AGENT_QUEUE_MAP[agent_id]
    return DEFAULT_QUEUE


class Dispatcher(Protocol):
    """Enqueue executions for the worker (Phase 6 seam)."""

    def dispatch_execution(
        self, execution_id: str, mission_id: str | None = None, agent_id: str | None = None
    ) -> None: ...

    def dispatch_resume(
        self,
        execution_id: str,
        decision: str,
        mission_id: str | None = None,
        agent_id: str | None = None,
    ) -> None: ...


class _CeleryDispatcher:
    """Default dispatcher: Celery, via a lazy import at call time."""

    def dispatch_execution(
        self, execution_id: str, mission_id: str | None = None, agent_id: str | None = None
    ) -> None:
        from app.worker.tasks import run_execution

        run_execution.apply_async(
            args=[execution_id], queue=queue_for_mission(mission_id, agent_id)
        )

    def dispatch_resume(
        self,
        execution_id: str,
        decision: str,
        mission_id: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        from app.worker.tasks import run_execution

        run_execution.apply_async(
            args=[execution_id],
            kwargs={"resume_decision": decision},
            queue=queue_for_mission(mission_id, agent_id),
        )


# Current dispatcher. Replaced only via ``set_dispatcher`` (or a test
# monkeypatching this module global) — never at import time.
_dispatcher: Dispatcher = _CeleryDispatcher()


def set_dispatcher(dispatcher: Dispatcher | None) -> None:
    """Inject the dispatcher used by ``dispatch_execution`` /"""
    global _dispatcher
    _dispatcher = dispatcher if dispatcher is not None else _CeleryDispatcher()


def dispatch_execution(
    execution_id: str, mission_id: str | None = None, agent_id: str | None = None
) -> None:
    """Enqueue only the execution id, on the queue for its mission / agent."""
    if agent_id is None:
        _dispatcher.dispatch_execution(execution_id, mission_id)
    else:
        _dispatcher.dispatch_execution(execution_id, mission_id, agent_id=agent_id)


def dispatch_resume(
    execution_id: str,
    decision: str,
    mission_id: str | None = None,
    agent_id: str | None = None,
) -> None:
    """Enqueue a resume of an INTERRUPTED execution with a human decision"""
    if agent_id is None:
        _dispatcher.dispatch_resume(execution_id, decision, mission_id)
    else:
        _dispatcher.dispatch_resume(execution_id, decision, mission_id, agent_id=agent_id)


async def create_execution_async(
    db: AsyncSession,
    mission_id: str,
    input_data: dict,
    session_id: str | None = None,
    user_id: str | None = None,
) -> tuple[Execution | None, list[str]]:
    """Create a QUEUED execution. Returns (execution, problems)."""
    mission = await mission_service.get_mission_async(db, mission_id)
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

        binding_problem = await session_service.check_session_binding_async(
            db, session_id, mission.id, mission.agent_id
        )
        if binding_problem is not None:
            return None, [binding_problem]
        ownership_problem = await session_service.check_session_ownership_async(
            db, session_id, user_id
        )
        if ownership_problem is not None:
            return None, [ownership_problem]

    execution = Execution(
        id=new_execution_id(),
        mission_id=mission.id,
        mission_version=mission.version,
        agent_id=mission.agent_id,
        session_id=session_id,
        user_id=user_id,
        input=input_data,
        status="QUEUED",
    )
    AsyncExecutionRepository(db).add(execution)
    await db.commit()
    await db.refresh(execution)

    try:
        dispatch_execution(execution.id, mission.id, agent_id=mission.agent_id)
    except Exception as exc:  # broker down etc. — do not leave a stuck QUEUED row
        execution.status = "FAILED"
        execution.error = f"dispatch failed: {exc}"
        execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        await db.commit()
        raise
    return execution, []


def create_execution(
    db: Session,
    mission_id: str,
    input_data: dict,
    session_id: str | None = None,
    user_id: str | None = None,
) -> tuple[Execution | None, list[str]]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        create_execution_async, db,
        mission_id,
        input_data,
        session_id=session_id,
        user_id=user_id,
    )


async def record_fast_answer_turn_async(
    db: AsyncSession,
    *,
    mission: Mission,
    session_id: str,
    user_id: str | None,
    message_id: str | None,
    message_text: str,
    reply: str,
    chat_id: str | None = None,
) -> str | None:
    """Record one router fast_answer/clarify turn as a terminal Execution."""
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
        await AsyncExecutionRepository(db).upsert_fast_answer_turn(
            execution_id=execution_id,
            mission_id=mission.id,
            mission_version=mission.version,
            agent_id=mission.agent_id,
            session_id=session_id,
            user_id=user_id,
            input_data=input_data,
            result_id=f"res_{uuid.uuid4().hex[:12]}",
            reply=reply,
            now=now,
            # The dialect insert resolves here (not only in the
            # repository) so it stays patchable at this module:
            # tests fault-inject execution_service.sqlite_insert
            # to prove this helper never raises.
            dialect_insert=(
                pg_insert
                if db.get_bind().dialect.name == "postgresql"
                else sqlite_insert
            ),
        )
        await db.commit()
        return execution_id
    except Exception as exc:  # noqa: BLE001 — best-effort history, never raise
        logger.warning("Could not record fast_answer turn: %s", exc)
        try:
            await db.rollback()
        except Exception:  # noqa: BLE001 — rollback itself is best-effort
            pass
        return None


def record_fast_answer_turn(
    db: Session,
    *,
    mission: Mission,
    session_id: str,
    user_id: str | None,
    message_id: str | None,
    message_text: str,
    reply: str,
    chat_id: str | None = None,
) -> str | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    _ = (mission.id, mission.version, mission.agent_id)
    return run_sync_service(
        record_fast_answer_turn_async, db,
        mission=mission,
        session_id=session_id,
        user_id=user_id,
        message_id=message_id,
        message_text=message_text,
        reply=reply,
        chat_id=chat_id,
    )


async def get_execution_async(
    db: AsyncSession, execution_id: str
) -> Execution | None:
    return await AsyncExecutionRepository(db).get(execution_id)


def get_execution(db: Session, execution_id: str) -> Execution | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_execution_async, db, execution_id)


async def try_claim_execution_async(
    db: AsyncSession, execution_id: str
) -> Execution | None:
    """Atomically move QUEUED -> RUNNING. Returns row when this worker claimed it."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = await AsyncExecutionRepository(db).try_claim(execution_id, now)
    if rows != 1:
        await db.rollback()
        return None
    await db.commit()
    return await AsyncExecutionRepository(db).get(execution_id)


def try_claim_execution(db: Session, execution_id: str) -> Execution | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(try_claim_execution_async, db, execution_id)


def execution_stale_threshold_seconds() -> int:
    """RUNNING reclaim must be below Celery visibility_timeout (P4/B2)."""
    from app.config import settings

    vis = settings.resolved_celery_visibility_timeout
    stale = settings.execution_stale_running_seconds
    if stale >= vis:
        return max(60, vis - 120)
    return stale


def execution_is_stale(execution: Execution) -> bool:
    """Pure (no DB) — stays sync."""
    if execution.status != "RUNNING" or execution.started_at is None:
        return False
    age = datetime.now(timezone.utc).replace(tzinfo=None) - execution.started_at
    return age.total_seconds() > execution_stale_threshold_seconds()


async def reap_stale_running_executions_async(
    db: AsyncSession, *, limit: int = 50
) -> dict:
    """Mark long-stuck RUNNING rows FAILED so operators can inspect and re-dispatch."""
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
        seconds=execution_stale_threshold_seconds()
    )
    rows = await AsyncExecutionRepository(db).list_stale_running(cutoff, limit)
    reaped = 0
    for row in rows:
        row.status = "FAILED"
        row.error = "stale RUNNING — worker did not finish (reaped)"
        row.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        reaped += 1
    if reaped:
        await db.commit()
    return {"reaped": reaped}


def reap_stale_running_executions(db: Session, *, limit: int = 50) -> dict:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(reap_stale_running_executions_async, db, limit=limit)


async def list_executions_async(
    db: AsyncSession,
    limit: int = 50,
    session_id: str | None = None,
    user_id: str | None = None,
) -> list[Execution]:
    """Executions, newest first. ``session_id`` narrows to one session"""
    return await AsyncExecutionRepository(db).list(
        limit=limit, session_id=session_id, user_id=user_id
    )


def list_executions(
    db: Session,
    limit: int = 50,
    session_id: str | None = None,
    user_id: str | None = None,
) -> list[Execution]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        list_executions_async, db, limit=limit, session_id=session_id, user_id=user_id
    )


async def cancel_execution_async(
    db: AsyncSession, execution_id: str
) -> Execution | None:
    """Mark QUEUED/RUNNING as CANCELLED. A running worker checks this flag"""
    execution = await AsyncExecutionRepository(db).get(execution_id)
    if execution is None:
        return None
    if execution.status in ("QUEUED", "RUNNING"):
        execution.status = "CANCELLED"
        execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        await db.commit()
        await db.refresh(execution)
        # SSE lifecycle event (A.2): a listening client learns at once
        # that the run was cancelled. Publishing never raises.
        from runtime.events import publish_execution_event

        publish_execution_event(execution.id, "status", status="CANCELLED")
    return execution


def cancel_execution(db: Session, execution_id: str) -> Execution | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(cancel_execution_async, db, execution_id)


async def get_execution_result_async(
    db: AsyncSession, execution_id: str
) -> ExecutionResult | None:
    return await AsyncExecutionResultRepository(db).get_result(execution_id)


def get_execution_result(db: Session, execution_id: str) -> ExecutionResult | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_execution_result_async, db, execution_id)


class ExecutionNotResumableError(ValueError):
    """The execution is not INTERRUPTED, so it cannot resume."""

    def __init__(self, status: str):
        super().__init__(f"Execution is {status}, not INTERRUPTED")
        self.status = status


async def resume_execution_async(
    db: AsyncSession, execution_id: str, decision: str
) -> Execution | None:
    """Resume an execution paused on ``interrupt_on`` (docs/interrupt.md)."""
    execution = await AsyncExecutionRepository(db).get(execution_id)
    if execution is None:
        return None
    if execution.status != "INTERRUPTED":
        raise ExecutionNotResumableError(execution.status)
    execution.status = "QUEUED"
    execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    await db.commit()
    try:
        dispatch_resume(
            execution_id, decision, execution.mission_id, agent_id=execution.agent_id
        )
    except Exception:  # noqa: BLE001 — broker down: keep the pause
        execution.status = "INTERRUPTED"
        execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        await db.commit()
        raise
    return execution


def resume_execution(
    db: Session, execution_id: str, decision: str
) -> Execution | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(resume_execution_async, db, execution_id, decision)
