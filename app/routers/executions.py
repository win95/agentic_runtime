"""Execution Manager — create, track and cancel executions.

POST /executions validates the request, creates the Execution record and
dispatches it to Celery. It returns immediately with status QUEUED; the
agent runs asynchronously in the worker.

D5 documented exception: this module imports ``runtime.events``
(``MAX_STREAM_SECONDS`` / ``HEARTBEAT_INTERVAL_SECONDS``) — the app ->
runtime import is allowed (event transport lives in ``runtime/``). No
NEW cross-boundary imports were added in Phase 5b.
"""

from __future__ import annotations

from types import SimpleNamespace

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.core.exceptions import (
    execution_problems_http,
    raise_mapped,
    require_found,
)
from app.core.pagination import pagination_limit
from app.core.security import (
    get_current_user,
    require_api_key_or_user,
    require_mission_for_role,
    require_own_execution,
)
from app.dependencies import get_execution_service
from app.schemas.execution import ExecutionCreate, ExecutionRead, ExecutionResumeRequest
from app.services import execution_service
from app.services.execution_stream import (
    execution_event_stream,
    execution_to_read,
)
from runtime.events import HEARTBEAT_INTERVAL_SECONDS, MAX_STREAM_SECONDS

router = APIRouter(
    prefix="/executions",
    tags=["executions"],
    dependencies=[Depends(require_api_key_or_user)],
)

# End-of-stream sentinel for the async SSE adapter below (D4). The sync
# generator's ``next()`` is pulled off-loop one event at a time; the
# sentinel marks exhaustion without letting ``StopIteration`` escape
# the async generator frame.
_STREAM_END = object()


@router.post("", response_model=ExecutionRead, status_code=202)
async def create_execution(
    payload: ExecutionCreate,
    db: AsyncSession = Depends(get_async_db),
    user: dict | None = Depends(get_current_user),
):
    # A plain JWT user may only run the guest mission; anything else is
    # 404 (never 403) so the API does not confirm the mission exists.
    require_mission_for_role(user, payload.mission_id)
    # Owner: a JWT user's own sub always wins (a JWT user cannot assert
    # someone else's id); a service-key call may assert an owner via
    # payload.user_id (agent_lark_me sync, D-LARK-11) — None means the
    # run stays a service-principal run, as before.
    asserted_user_id = payload.user_id if user is None else None
    try:
        # Public sync name, NOT the async implementation: tests
        # monkeypatch ``execution_service.create_execution``
        # (``tests/test_lark_sync.py``), so the router must resolve
        # that name. It runs off-loop in a threadpool; the wrapper
        # ignores the passed session (it runs the async implementation
        # on a fresh AsyncSession).
        execution, problems = await run_sync(
            lambda: execution_service.create_execution(
                db,
                payload.mission_id,
                payload.input,
                session_id=payload.session_id,
                user_id=user.get("sub") if user is not None else asserted_user_id,
            )
        )
    except Exception as exc:  # dispatch failure (broker down, ...)
        raise HTTPException(status_code=502, detail=f"dispatch failed: {exc}") from exc
    if execution is None:
        raise execution_problems_http(problems)
    return execution_to_read(execution)


@router.get("", response_model=list[ExecutionRead])
async def list_executions(
    limit: int = pagination_limit(),
    session_id: str | None = None,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    return [
        execution_to_read(e)
        for e in await exec_svc.list_executions(
            limit=limit,
            session_id=session_id,
            user_id=user.get("sub") if user is not None else None,
        )
    ]


@router.get("/{execution_id}")
async def get_execution(
    execution_id: str,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    execution = require_found(
        await exec_svc.get_execution(execution_id), "Execution not found"
    )
    require_own_execution(execution, user)
    return execution_to_read(execution)


async def _async_event_stream(
    execution_id: str,
    *,
    max_stream_seconds: float,
    heartbeat_interval_seconds: float,
):
    """Async adapter over the sync SSE generator (D4).

    ``execution_event_stream`` stays a sync generator (own
    ``SessionLocal``, Redis pub/sub, poll + sleep — see
    ``app/services/execution_stream.py``). Each ``next()`` runs in a
    threadpool so the sync iterator never blocks the event loop; the
    generator itself is advanced strictly one event at a time, so its
    session/pubsub see sequential use only.
    """
    gen = execution_event_stream(
        execution_id,
        max_stream_seconds=max_stream_seconds,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
    )
    while True:
        event = await run_sync(lambda: next(gen, _STREAM_END))
        if event is _STREAM_END:
            return
        yield event


@router.get("/{execution_id}/stream")
async def stream_execution(
    execution_id: str,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    """Server-Sent Events for one execution's lifecycle (A.2).

    Emits ``status`` events (RUNNING, INTERRUPTED, terminal) and
    closes on the terminal event or after MAX_STREAM_SECONDS. The
    payload carries no output — the client fetches the full result
    from ``GET /executions/{id}/result`` when the stream ends. Same
    ownership rule as GET: another user's run is 404.
    """
    execution = require_found(
        await exec_svc.get_execution(execution_id), "Execution not found"
    )
    require_own_execution(execution, user)
    return StreamingResponse(
        _async_event_stream(
            execution_id,
            max_stream_seconds=MAX_STREAM_SECONDS,
            heartbeat_interval_seconds=HEARTBEAT_INTERVAL_SECONDS,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{execution_id}/cancel", response_model=ExecutionRead)
async def cancel_execution(
    execution_id: str,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    execution = require_found(
        await exec_svc.get_execution(execution_id), "Execution not found"
    )
    require_own_execution(execution, user)
    return execution_to_read(
        require_found(
            await exec_svc.cancel_execution(execution_id),
            "Execution not found",
        )
    )


@router.post("/{execution_id}/resume", response_model=ExecutionRead)
async def resume_execution(
    execution_id: str,
    payload: ExecutionResumeRequest,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    """Resume an execution paused on ``interrupt_on`` (docs/interrupt.md).

    Only an INTERRUPTED execution resumes, and only with its owner's
    decision (same ownership rule as GET — another user's run is 404).
    The row goes INTERRUPTED -> QUEUED and the worker resumes the SAME
    execution with the decision; the gated tool then runs (approve) or
    is skipped (reject). If the dispatch fails (broker down) the row
    goes back to INTERRUPTED, so the pause survives and the resume can
    be retried — the pause is only consumed by a decision that reaches
    the worker.
    """
    execution = require_found(
        await exec_svc.get_execution(execution_id), "Execution not found"
    )
    require_own_execution(execution, user)
    try:
        resumed = await exec_svc.resume_execution(
            execution_id, payload.decision
        )
    except execution_service.ExecutionNotResumableError as exc:
        raise_mapped(exc)
    except Exception as exc:  # noqa: BLE001 — broker down: keep the pause
        raise HTTPException(
            status_code=502, detail=f"resume dispatch failed: {exc}"
        ) from exc
    return execution_to_read(
        require_found(resumed, "Execution not found")
    )
