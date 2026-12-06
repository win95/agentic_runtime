"""Session reader — one conversation of one agent (Option B).

``GET /sessions/{session_id}`` returns the session summary plus its
executions, oldest first (conversation order). A session with no
executions is a 404; a malformed id is a 422. Sessions are created
implicitly by ``POST /executions`` (docs/sessions.md) — there is no
separate create endpoint.

D5 documented exception: this module imports ``runtime.security``
(``is_valid_session_id``) — the app -> runtime import is allowed
(input validation lives in ``runtime/``). No NEW cross-boundary
imports were added in Phase 5b.
"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException

from app.core.exceptions import require_found
from app.core.security import get_current_user, require_api_key_or_user
from app.dependencies import get_session_service
from app.schemas.session import SessionRead
from app.services.execution_stream import execution_to_read
from runtime.security import is_valid_session_id

router = APIRouter(
    prefix="/sessions",
    tags=["sessions"],
    dependencies=[Depends(require_api_key_or_user)],
)


@router.get("/{session_id}", response_model=SessionRead)
async def get_session(
    session_id: str,
    svc: SimpleNamespace = Depends(get_session_service),
    user: dict | None = Depends(get_current_user),
):
    if not is_valid_session_id(session_id):
        raise HTTPException(
            status_code=422,
            detail="Invalid session_id: must match ^[A-Za-z0-9_-]{1,64}$",
        )
    # User-bound sessions (docs/sessions.md): a JWT user only reads
    # their own sessions — another user's session is 404, exactly as
    # if it did not exist. Service-key calls stay unrestricted.
    if user is not None:
        problem = await svc.check_session_ownership(
            session_id, user.get("sub")
        )
        if problem is not None:
            raise HTTPException(status_code=404, detail="Session not found")
    summary = require_found(
        await svc.get_session_summary(session_id), "Session not found"
    )
    return SessionRead(
        session_id=summary["session_id"],
        agent_id=summary["agent_id"],
        mission_id=summary["mission_id"],
        execution_count=summary["execution_count"],
        first_created_at=summary["first_created_at"],
        last_created_at=summary["last_created_at"],
        executions=[execution_to_read(e) for e in summary["executions"]],
    )
