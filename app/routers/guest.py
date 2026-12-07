"""Guest API (demo) — public guest chat.

JWT-only: guests register/login via the user service and call with a
Bearer token. The mission is whichever mission has
``harness.guest_channel.exposes_public_chat`` (resolved by a light
guest-routing scan — DB when ``HARNESS_SOURCE=db``, seed files
otherwise — not the harness index). Guests use this route instead of
``POST /executions``, which is limited to missions with
``harness.security.user_runnable`` for JWT users.

Flow: ``POST /guest/chat`` creates a QUEUED execution and returns
immediately; the client polls ``GET /executions/{id}/result`` with
the same Bearer token (the results router enforces ownership, so a
guest only ever sees their own runs). ``GET /guest/sessions`` lists
the caller's own sessions.

``guest_id`` and ``channel`` in the execution input come from the
server (JWT sub), never from the request body — the guest cannot
impersonate another user to the agent.

D5 documented exception: this module imports
``runtime.harness.registry`` (``guest_chat_mission_id``) — the app ->
runtime import is allowed (harness/guest-channel config lives in
``runtime/``). No NEW cross-boundary imports were added in Phase 5b.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.core.rate_limit import check_guest_rate_limit
from app.core.security import require_jwt_user
from app.dependencies import get_session_service
from app.schemas.session import GuestChatCreate, GuestChatRead, GuestSessionRead
from app.services import execution_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/guest", tags=["guest"])

@router.post("/chat", response_model=GuestChatRead, status_code=202)
async def guest_chat(
    payload: GuestChatCreate,
    db: AsyncSession = Depends(get_async_db),
    user: dict = Depends(require_jwt_user),
):
    from runtime.harness.registry import (
        GuestChatMisconfiguredError,
        guest_chat_mission_id,
    )

    sub = user.get("sub")
    check_guest_rate_limit(sub)
    try:
        mission_id = guest_chat_mission_id()
    except GuestChatMisconfiguredError as exc:
        logger.error("Guest chat unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Guest chat is temporarily unavailable",
        ) from exc
    # Public sync name (same patch point as POST /executions — see
    # app/routers/executions.py); run off-loop in a threadpool.
    execution, problems = await run_sync(
        lambda: execution_service.create_execution(
            db,
            mission_id,
            {"message": payload.message, "guest_id": sub, "channel": "guest_api"},
            session_id=payload.session_id,
            user_id=sub,
        )
    )
    if execution is None:
        if problems == ["__mission_not_found__"]:
            raise HTTPException(
                status_code=404, detail=f"Mission {mission_id} not found"
            )
        raise HTTPException(
            status_code=422, detail=f"Invalid execution input: {problems}"
        )
    return GuestChatRead(
        execution_id=execution.id,
        session_id=execution.session_id,
        status=execution.status,
    )


@router.get("/sessions", response_model=list[GuestSessionRead])
async def guest_sessions(
    session_svc: SimpleNamespace = Depends(get_session_service),
    user: dict = Depends(require_jwt_user),
):
    return [
        GuestSessionRead(
            session_id=row["session_id"],
            mission_id=row["mission_id"],
            execution_count=row["execution_count"],
            last_created_at=row["last_created_at"],
        )
        for row in await session_svc.list_user_sessions(user.get("sub"))
    ]
