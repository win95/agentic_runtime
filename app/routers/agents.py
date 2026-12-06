"""Agent Manager — CRUD over Agent config (model, prompt, allowed tools)."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import not_found, raise_mapped, require_found
from app.core.security import require_api_key
from app.dependencies import get_agent_service
from app.schemas.agent import AgentCreate, AgentRead

router = APIRouter(
    prefix="/agents", tags=["agents"], dependencies=[Depends(require_api_key)]
)


@router.post("", response_model=AgentRead, status_code=201)
async def create_agent(
    payload: AgentCreate, svc: SimpleNamespace = Depends(get_agent_service)
):
    try:
        return await svc.create_agent(payload.model_dump())
    except Exception as exc:
        raise_mapped(exc)


@router.get("", response_model=list[AgentRead])
async def list_agents(svc: SimpleNamespace = Depends(get_agent_service)):
    return await svc.list_agents()


@router.get("/{agent_id}", response_model=AgentRead)
async def get_agent(
    agent_id: str, svc: SimpleNamespace = Depends(get_agent_service)
):
    return require_found(await svc.get_agent(agent_id), "Agent not found")


@router.delete("/{agent_id}", status_code=204)
async def delete_agent(
    agent_id: str, svc: SimpleNamespace = Depends(get_agent_service)
):
    try:
        deleted = await svc.delete_agent(agent_id)
    except Exception as exc:
        raise_mapped(exc)
    if not deleted:
        not_found("Agent not found")
    return None
