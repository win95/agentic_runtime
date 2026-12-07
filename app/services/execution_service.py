"""Execution service — create an Execution and dispatch it to Celery.

The API only validates, persists the Execution record and enqueues the
execution id. It never runs the agent itself (HTTP lifecycle != agent
lifecycle). The worker (app/worker/tasks.py) does the actual run.

Phase 5b (D1b): the DB implementations are async (``<name>_async``,
``AsyncSession`` + Phase 5a async repositories); every public DB
function keeps its sync name + signature as a sync-compat wrapper
around the async implementation (see ``app.services.mission_service``
for the shim contract). Pure helpers (``new_execution_id``,
``validate_execution_input``, ``queue_for_mission``,
``dispatch_execution`` / ``dispatch_resume``,
``execution_stale_threshold_seconds`` / ``execution_is_stale``) stay
sync — ``dispatch_*`` are also test patch points
(``tests/test_fast_router_endpoint.py`` etc. patch
``execution_service.dispatch_execution``), so they must stay plain
module-level sync functions.

Phase 6: dispatch goes through an injectable ``Dispatcher`` (see
below). The module-level ``dispatch_execution`` / ``dispatch_resume``
keep their EXACT signatures (2-arg / 3-arg — the mission id selects
the Celery queue, and the 1-arg test stubs fail at baseline by
design) and stay the patch points; they now delegate to the current
dispatcher. The default dispatcher lazy-imports ``app.worker.tasks``
at call time, exactly as before, so there is still no import-time
service↔worker cycle. A test or caller can inject a fake with
``set_dispatcher`` (or by monkeypatching ``execution_service._dispatcher``)
without touching ``app.worker.tasks``; ``set_dispatcher(None)``
restores the default.

D5 documented exception: this module imports ``runtime.security``
(``is_valid_session_id``, ``sanitize_input_value``,
``validate_execution_input_data``) and ``runtime.events``
(``publish_execution_event`` in ``cancel_execution``) — the app ->
runtime imports are allowed exceptions (input validation and event
transport live in ``runtime/``), not layering violations to "fix" by
duplication. No NEW cross-boundary imports were added in Phase 5b.
"""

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
    """Validate one execution input (Layer 1 of the prompt-injection
    defense). Returns a list of problems (empty = valid): missing
    required fields, oversized input, overlong string fields, an
    ``asset_id`` outside the allowlist, or malformed/out-of-order dates.
    Pure (no DB) — stays sync.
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


class Dispatcher(Protocol):
    """Enqueue executions for the worker (Phase 6 seam).

    The service layer depends on this protocol, not on
    ``app.worker.tasks`` directly — the worker is sync Celery code
    and the service must not import it at module load time (that
    would close the service↔worker import cycle). Any object with
    these two methods is a dispatcher (a ``SimpleNamespace`` fake
    works — no ``isinstance`` check is ever made).
    """

    def dispatch_execution(
        self, execution_id: str, mission_id: str | None = None
    ) -> None: ...

    def dispatch_resume(
        self, execution_id: str, decision: str, mission_id: str | None = None
    ) -> None: ...


class _CeleryDispatcher:
    """Default dispatcher: Celery, via a lazy import at call time.

    The ``app.worker.tasks`` import happens inside each method (not
    at module load) so importing this service never needs a live
    broker or the worker module — exactly the behaviour the old
    module-level ``dispatch_*`` functions had.
    """

    def dispatch_execution(
        self, execution_id: str, mission_id: str | None = None
    ) -> None:
        from app.worker.tasks import run_execution

        run_execution.apply_async(
            args=[execution_id], queue=queue_for_mission(mission_id)
        )

    def dispatch_resume(
        self, execution_id: str, decision: str, mission_id: str | None = None
    ) -> None:
        from app.worker.tasks import run_execution

        run_execution.apply_async(
            args=[execution_id],
            kwargs={"resume_decision": decision},
            queue=queue_for_mission(mission_id),
        )


# Current dispatcher. Replaced only via ``set_dispatcher`` (or a test
# monkeypatching this module global) — never at import time.
_dispatcher: Dispatcher = _CeleryDispatcher()


def set_dispatcher(dispatcher: Dispatcher | None) -> None:
    """Inject the dispatcher used by ``dispatch_execution`` /
    ``dispatch_resume`` (Phase 6 seam).

    Pass a fake (any object with the two ``Dispatcher`` methods) to
    enqueue without a broker; pass ``None`` to restore the default
    Celery dispatcher. Callers (routers, worker) need no change —
    they keep calling the module-level ``dispatch_*`` functions,
    which delegate here.
    """
    global _dispatcher
    _dispatcher = dispatcher if dispatcher is not None else _CeleryDispatcher()


def dispatch_execution(execution_id: str, mission_id: str | None = None) -> None:
    """Enqueue only the execution id, on the queue for its mission.

    Delegates to the current dispatcher (default: Celery, lazy
    ``app.worker.tasks`` import at call time, so the API process
    does not need a live broker at import time). Tests monkeypatch
    this function to assert the dispatch without a broker.
    """
    _dispatcher.dispatch_execution(execution_id, mission_id)


def dispatch_resume(
    execution_id: str, decision: str, mission_id: str | None = None
) -> None:
    """Enqueue a resume of an INTERRUPTED execution with a human decision
    (docs/interrupt.md). Same delegation pattern as dispatch_execution:
    tests monkeypatch this function to assert the dispatch without a broker.
    """
    _dispatcher.dispatch_resume(execution_id, decision, mission_id)


async def create_execution_async(
    db: AsyncSession,
    mission_id: str,
    input_data: dict,
    session_id: str | None = None,
    user_id: str | None = None,
) -> tuple[Execution | None, list[str]]:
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
        dispatch_execution(execution.id, mission.id)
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
    """Sync-compat wrapper (D1b) — see the module docstring.

    NOTE: tests monkeypatch this name (``tests/test_lark_sync.py``),
    and the executions/threads/guest/permissions routers call this
    public name (not ``create_execution_async``) so the patch still
    applies — see ``app/routers/executions.py``.
    """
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
    """Sync-compat wrapper (D1b) — see the module docstring.

    The ``mission`` may belong to the caller's sync session, so its
    attributes are touched here, on the calling thread, before the
    object crosses into the worker thread (the wrapper thread never
    touches the caller's session).
    """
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
    """Executions, newest first. ``session_id`` narrows to one session
    (a filter, not an identifier — an unknown id just matches nothing).
    ``user_id`` narrows to one user's runs; callers pass it only for a
    JWT user, so a user never sees another user's executions.
    """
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
    """Mark QUEUED/RUNNING as CANCELLED. A running worker checks this flag
    before starting and after finishing, and will not overwrite the result
    of a cancelled execution."""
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
    """The execution is not INTERRUPTED, so it cannot resume.
    The API maps this to 409 Conflict."""

    def __init__(self, status: str):
        super().__init__(f"Execution is {status}, not INTERRUPTED")
        self.status = status


async def resume_execution_async(
    db: AsyncSession, execution_id: str, decision: str
) -> Execution | None:
    """Resume an execution paused on ``interrupt_on`` (docs/interrupt.md).

    Only an INTERRUPTED execution resumes — anything else raises
    ExecutionNotResumableError (409). The row goes INTERRUPTED ->
    QUEUED and the worker resumes the SAME execution with the
    decision; the gated tool then runs (approve) or is skipped
    (reject). If the dispatch fails (broker down) the row goes back
    to INTERRUPTED, so the pause survives and the resume can be
    retried — the pause is only consumed by a decision that reaches
    the worker. Returns None when the execution does not exist.
    """
    execution = await AsyncExecutionRepository(db).get(execution_id)
    if execution is None:
        return None
    if execution.status != "INTERRUPTED":
        raise ExecutionNotResumableError(execution.status)
    execution.status = "QUEUED"
    execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    await db.commit()
    try:
        dispatch_resume(execution_id, decision, execution.mission_id)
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
