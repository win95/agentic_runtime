"""Agent versions — list and activate immutable agent configs (Option C).

A version pins the agent's system prompt, model, temperature, allowed
tools and tool manifest in one row. Rollback is activating an older
version; creating a version is done by the seed loader or by
``scripts/register_agent_version.py``, not by this router.
"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import raise_mapped, require_found
from app.core.security import require_api_key
from app.dependencies import get_agent_service, get_agent_version_service
from app.models.mission import Agent
from app.schemas.agent import AgentVersionRead

router = APIRouter(
    prefix="/agents/{agent_id}/versions",
    tags=["agent_versions"],
    dependencies=[Depends(require_api_key)],
)


async def _require_agent(
    agent_svc: SimpleNamespace, agent_id: str
) -> Agent:
    return require_found(await agent_svc.get_agent(agent_id), "Agent not found")


@router.get("", response_model=list[AgentVersionRead])
async def list_versions(
    agent_id: str,
    agent_svc: SimpleNamespace = Depends(get_agent_service),
    version_svc: SimpleNamespace = Depends(get_agent_version_service),
):
    await _require_agent(agent_svc, agent_id)
    return await version_svc.list_versions(agent_id)


@router.get("/{version}", response_model=AgentVersionRead)
async def get_version(
    agent_id: str,
    version: int,
    agent_svc: SimpleNamespace = Depends(get_agent_service),
    version_svc: SimpleNamespace = Depends(get_agent_version_service),
):
    await _require_agent(agent_svc, agent_id)
    return require_found(
        await version_svc.get_version(agent_id, version),
        "Agent version not found",
    )


@router.post("/{version}/activate", response_model=AgentVersionRead)
async def activate_version(
    agent_id: str,
    version: int,
    agent_svc: SimpleNamespace = Depends(get_agent_service),
    version_svc: SimpleNamespace = Depends(get_agent_version_service),
):
    await _require_agent(agent_svc, agent_id)
    try:
        return await version_svc.activate_version(agent_id, version)
    except Exception as exc:
        raise_mapped(exc)
