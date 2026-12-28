"""``POST /chat`` — one chat turn answered in this request (runtime/chat.py)."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import require_api_key
from app.dependencies import get_mission_service
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import agent_version_service, mission_service
from infra.config import settings
from infra.db import get_async_db
from runtime.chat import ChatError, ChatOverBudget, ChatTimeout, run_chat

# Service callers only: ``context`` is trusted to say who is asking.
router = APIRouter(tags=["chat"], dependencies=[Depends(require_api_key)])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    db: AsyncSession = Depends(get_async_db),
    mission_svc: SimpleNamespace = Depends(get_mission_service),
) -> ChatResponse:
    mission = await mission_svc.get_mission(req.mission_id)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found")
    mission_dict = mission_service.mission_to_dict(mission)
    version = await agent_version_service.get_active_version_async(db, mission.agent_id or "")
    if version is None:
        raise HTTPException(status_code=409, detail="The mission's agent has no active version")
    # The turn waits on the model for seconds: hand the connection back first.
    db.expunge_all()
    await db.close()
    try:
        reply = await run_chat(
            mission_dict,
            version,
            message=req.message,
            context=req.context,
            chat_id=req.chat_id,
            user_email=req.user_email,
            attachments=[a.model_dump() for a in req.attachments],
            timeout_seconds=settings.chat_timeout_seconds,
        )
    except ChatOverBudget as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ChatTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ChatError as exc:
        raise HTTPException(status_code=502, detail=f"No answer: {exc}") from exc
    return ChatResponse(
        reply=reply.text,
        run_id=reply.run_id,
        tools_used=reply.tools_used,
        cost_usd=reply.cost_usd,
    )
