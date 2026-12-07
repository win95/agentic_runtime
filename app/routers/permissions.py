"""Human approval for destructive tool calls (Option C, docs/hooks.md).

The ``request_permission`` hook denies ``delete_mission`` /
``cancel_execution`` until a human approves the pending request here.
Approving marks the request approved (single-use, 60-minute window)
and re-dispatches the original execution, so the agent retries the
call with the approval in place. Denying ends it: no re-dispatch.
"""

from __future__ import annotations

from types import SimpleNamespace

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.core.exceptions import require_found
from app.core.pagination import pagination_limit
from app.core.security import require_api_key
from app.dependencies import get_execution_service, get_permission_service
from app.schemas.permission import PermissionDecision, PermissionRequestRead
from app.services import execution_service

router = APIRouter(
    prefix="/permissions", tags=["permissions"], dependencies=[Depends(require_api_key)]
)


def _to_read(row, redispatched_execution_id: str | None = None) -> PermissionRequestRead:
    return PermissionRequestRead(
        request_id=row.id,
        execution_id=row.execution_id,
        mission_id=row.mission_id,
        agent_id=row.agent_id,
        tool_name=row.tool_name,
        target=row.target,
        tool_input=dict(row.tool_input or {}),
        status=row.status,
        decision_note=row.decision_note,
        created_at=row.created_at,
        decided_at=row.decided_at,
        expires_at=row.expires_at,
        redispatched_execution_id=redispatched_execution_id,
    )


@router.get("", response_model=list[PermissionRequestRead])
async def list_pending(
    limit: int = pagination_limit(),
    svc: SimpleNamespace = Depends(get_permission_service),
):
    """Pending approval requests, oldest first."""
    return [_to_read(row) for row in await svc.list_pending(limit=limit)]


@router.get("/{request_id}", response_model=PermissionRequestRead)
async def get_one(
    request_id: str,
    svc: SimpleNamespace = Depends(get_permission_service),
):
    return _to_read(
        require_found(
            await svc.get_request(request_id),
            "Permission request not found",
        )
    )


@router.post("/{request_id}/approve", response_model=PermissionRequestRead)
async def approve(
    request_id: str,
    payload: PermissionDecision | None = None,
    db: AsyncSession = Depends(get_async_db),
    svc: SimpleNamespace = Depends(get_permission_service),
    exec_svc: SimpleNamespace = Depends(get_execution_service),
):
    """Approve a pending request and re-dispatch the original execution.

    The approval is single-use with a 60-minute window; the re-run
    claims it when the agent retries the destructive call. The
    re-dispatched execution keeps the original execution's owner, so
    the user who started it can still read its result. When the
    original execution cannot be re-dispatched (execution gone,
    mission deleted, input no longer valid, broker down) this returns
    an error naming the cause — the approval still stands, so
    re-dispatch manually within the window instead of approving again.
    """
    row = require_found(
        await svc.get_request(request_id),
        "Permission request not found",
    )
    if row.status != "pending":
        raise HTTPException(status_code=409, detail="Permission request is not pending")
    execution = (
        await exec_svc.get_execution(row.execution_id)
        if row.execution_id
        else None
    )
    if execution is None:
        raise HTTPException(
            status_code=422,
            detail="Original execution not found; cannot re-dispatch",
        )
    try:
        # Public sync name (same patch point as POST /executions — see
        # app/routers/executions.py); run off-loop in a threadpool.
        # Scalars are read here, on the endpoint thread, so the
        # ORM row never crosses into the worker thread.
        mission_id = execution.mission_id
        input_data = dict(execution.input or {})
        session_id = execution.session_id
        owner_id = execution.user_id
        new_execution, problems = await run_sync(
            lambda: execution_service.create_execution(
                db,
                mission_id,
                input_data,
                session_id=session_id,
                user_id=owner_id,
            )
        )
    except Exception as exc:  # dispatch failure (broker down, ...)
        raise HTTPException(
            status_code=502, detail=f"re-dispatch failed: {exc}"
        ) from exc
    if new_execution is None:
        raise HTTPException(
            status_code=422,
            detail=f"Re-dispatch failed: {problems}; approve again after fixing",
        )
    approved = await svc.approve_request(
        request_id, note=payload.note if payload else None
    )
    if approved is None:
        await exec_svc.cancel_execution(new_execution.id)
        raise HTTPException(
            status_code=409,
            detail="Permission request is no longer pending; "
            "re-dispatched run was cancelled",
        )
    return _to_read(approved, redispatched_execution_id=new_execution.id)


@router.post("/{request_id}/deny", response_model=PermissionRequestRead)
async def deny(
    request_id: str,
    payload: PermissionDecision | None = None,
    svc: SimpleNamespace = Depends(get_permission_service),
):
    """Deny a pending request. No re-dispatch happens."""
    require_found(
        await svc.get_request(request_id),
        "Permission request not found",
    )
    denied = await svc.deny_request(
        request_id, note=payload.note if payload else None
    )
    if denied is None:
        raise HTTPException(status_code=409, detail="Permission request is not pending")
    return _to_read(denied)
