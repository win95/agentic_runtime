"""Threads / Runs — the MDA Agent Server shape over sessions/executions.

A thread is a session (``thread_id`` is the ``session_id``) and a run
is an execution (``run_id`` is the ``execution_id``). These routes are
thin aliases: they create no tables and run no agent themselves — they
read and dispatch through the existing session/execution services, so
``GET /threads/{id}`` and ``GET /sessions/{id}`` always agree, as do
``GET /runs/{id}`` and ``GET /executions/{id}``.

Ownership mirrors the aliased routes exactly: a JWT user only touches
their own threads/runs (another user's is 404); service-key calls stay
unrestricted. Creating a run in a thread needs no ownership check —
like ``POST /executions``, the run is owned by whoever creates it, and
a thread with no runs yet does not exist to own.

D5 documented exception: this module imports ``runtime.guest_result``
(guest-result projection) and ``runtime.security``
(``is_valid_session_id``) — the app -> runtime imports are allowed
(guest projection and input validation live in ``runtime/``). No NEW
cross-boundary imports were added in Phase 5b.
"""

from __future__ import annotations

from types import SimpleNamespace

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.core.exceptions import execution_problems_http, require_found
from app.core.security import (
    get_current_user,
    require_api_key_or_user,
    require_mission_for_role,
    require_own_execution,
)
from app.dependencies import get_execution_service, get_session_service
from app.schemas.execution import ExecutionResultRead
from app.schemas.thread import RunRead, ThreadRead, ThreadRunCreate
from app.services import execution_service, session_service
from runtime.guest_result import is_guest_api_execution, project_guest_result
from runtime.security import is_valid_session_id

threads_router = APIRouter(
    prefix="/threads",
    tags=["threads"],
    dependencies=[Depends(require_api_key_or_user)],
)

runs_router = APIRouter(
    prefix="/runs",
    tags=["runs"],
    dependencies=[Depends(require_api_key_or_user)],
)


def _to_run_read(execution) -> RunRead:
    return RunRead(
        run_id=execution.id,
        thread_id=execution.session_id,
        mission_id=execution.mission_id,
        agent_id=execution.agent_id,
        status=execution.status,
        error=execution.error,
        created_at=execution.created_at,
        started_at=execution.started_at,
        finished_at=execution.finished_at,
    )


def _to_thread_read(summary: dict) -> ThreadRead:
    return ThreadRead(
        thread_id=summary["session_id"],
        agent_id=summary["agent_id"],
        mission_id=summary["mission_id"],
        execution_count=summary["execution_count"],
        first_created_at=summary["first_created_at"],
        last_created_at=summary["last_created_at"],
        runs=[_to_run_read(e) for e in summary["executions"]],
    )


def _check_thread_id(thread_id: str) -> None:
    if not is_valid_session_id(thread_id):
        raise HTTPException(
            status_code=422,
            detail="Invalid thread_id: must match ^[A-Za-z0-9_-]{1,64}$",
        )


async def _check_thread_ownership(
    session_svc: SimpleNamespace, thread_id: str, user: dict | None
) -> None:
    if user is not None:
        problem = await session_svc.check_session_ownership(
            thread_id, user.get("sub")
        )
        if problem is not None:
            raise HTTPException(status_code=404, detail="Thread not found")


async def _get_thread_summary(
    session_svc: SimpleNamespace, thread_id: str, user: dict | None
) -> dict:
    _check_thread_id(thread_id)
    await _check_thread_ownership(session_svc, thread_id, user)
    return require_found(
        await session_svc.get_session_summary(thread_id), "Thread not found"
    )


@threads_router.post("", response_model=ThreadRead, status_code=201)
async def create_thread():
    """Mint a thread id. The thread has no row until its first run —
    like sessions, threads are created implicitly by their first run,
    so GET on this id is 404 until then.
    """
    return ThreadRead(thread_id=session_service.new_session_id())


@threads_router.get("/{thread_id}", response_model=ThreadRead)
async def get_thread(
    thread_id: str,
    session_svc: SimpleNamespace = Depends(get_session_service),
    user: dict | None = Depends(get_current_user),
):
    return _to_thread_read(
        await _get_thread_summary(session_svc, thread_id, user)
    )


@threads_router.get("/{thread_id}/runs", response_model=list[RunRead])
async def list_thread_runs(
    thread_id: str,
    session_svc: SimpleNamespace = Depends(get_session_service),
    user: dict | None = Depends(get_current_user),
):
    summary = await _get_thread_summary(session_svc, thread_id, user)
    return [_to_run_read(e) for e in summary["executions"]]


@threads_router.post(
    "/{thread_id}/runs", response_model=RunRead, status_code=202
)
async def create_thread_run(
    thread_id: str,
    payload: ThreadRunCreate,
    db: AsyncSession = Depends(get_async_db),
    user: dict | None = Depends(get_current_user),
):
    """Run a mission in a thread — the MDA-shaped ``POST /executions``."""
    _check_thread_id(thread_id)
    require_mission_for_role(user, payload.mission_id)
    try:
        # Public sync name (test patch point — see
        # app/routers/executions.py); run off-loop in a threadpool.
        # The wrapper ignores the passed session (it runs the async
        # implementation on a fresh AsyncSession).
        execution, problems = await run_sync(
            lambda: execution_service.create_execution(
                db,
                payload.mission_id,
                payload.input,
                session_id=thread_id,
                user_id=user.get("sub") if user is not None else None,
            )
        )
    except Exception as exc:  # dispatch failure (broker down, ...)
        raise HTTPException(status_code=502, detail=f"dispatch failed: {exc}") from exc
    if execution is None:
        raise execution_problems_http(problems)
    return _to_run_read(execution)


@runs_router.get("/{run_id}", response_model=RunRead)
async def get_run(
    run_id: str,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    execution = require_found(
        await exec_svc.get_execution(run_id), "Run not found"
    )
    require_own_execution(execution, user)
    return _to_run_read(execution)


@runs_router.get("/{run_id}/result", response_model=ExecutionResultRead)
async def get_run_result(
    run_id: str,
    exec_svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    # Same read as GET /executions/{id}/result (see app/routers/results.py).
    execution = require_found(
        await exec_svc.get_execution(run_id), "Run not found"
    )
    require_own_execution(execution, user)
    result = require_found(
        await exec_svc.get_execution_result(run_id), "Result not ready yet"
    )
    output = dict(result.output or {})
    evidence = list(result.evidence or [])
    if is_guest_api_execution(execution.input):
        output, evidence = project_guest_result(
            output,
            evidence,
            session_id=execution.session_id,
            execution_input=execution.input,
        )
    return ExecutionResultRead(
        execution_id=result.execution_id,
        output=output,
        evidence=evidence,
        created_at=result.created_at,
    )
