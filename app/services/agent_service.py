"""Agent service — CRUD over Agent config rows."""

from __future__ import annotations

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.repositories.async_agent_repository import (
    AsyncAgentRepository,
    AsyncAgentVersionRepository,
)
from app.services._sync_compat import run_sync_service
from infra.models.mission import Agent


class AgentAlreadyExistsError(ValueError):
    """An agent with this id already exists. The API maps this to 409"""

    def __init__(self, agent_id: str):
        super().__init__(f"Agent {agent_id} already exists")
        self.agent_id = agent_id


class AgentHasVersionsError(Exception):
    """An agent with versions cannot be deleted (would orphan its"""

    def __init__(self, agent_id: str, version_count: int):
        super().__init__(f"Agent {agent_id} has {version_count} version(s)")
        self.agent_id = agent_id
        self.version_count = version_count


async def create_agent_async(db: AsyncSession, data: dict) -> Agent:
    """Insert an agent. Raises AgentAlreadyExistsError (409) when the"""
    if await AsyncAgentRepository(db).get(data["id"]) is not None:
        raise AgentAlreadyExistsError(data["id"])
    agent = Agent(**data)
    AsyncAgentRepository(db).add(agent)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise AgentAlreadyExistsError(data["id"]) from None
    await db.refresh(agent)
    return agent


def create_agent(db: Session, data: dict) -> Agent:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(create_agent_async, db, data)


async def list_agents_async(db: AsyncSession) -> list[Agent]:
    return await AsyncAgentRepository(db).list()


def list_agents(db: Session) -> list[Agent]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_agents_async, db)


async def get_agent_async(db: AsyncSession, agent_id: str) -> Agent | None:
    return await AsyncAgentRepository(db).get(agent_id)


def get_agent(db: Session, agent_id: str) -> Agent | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_agent_async, db, agent_id)


async def delete_agent_async(db: AsyncSession, agent_id: str) -> bool:
    """Delete an agent. Returns False when it does not exist."""
    agent = await AsyncAgentRepository(db).get(agent_id)
    if agent is None:
        return False
    version_count = await AsyncAgentVersionRepository(db).count_for_agent(agent_id)
    if version_count > 0:
        raise AgentHasVersionsError(agent_id, version_count)
    await AsyncAgentRepository(db).delete(agent)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        count = await AsyncAgentVersionRepository(db).count_for_agent(agent_id)
        if count > 0:
            raise AgentHasVersionsError(agent_id, count) from None
        raise
    return True


def delete_agent(db: Session, agent_id: str) -> bool:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(delete_agent_async, db, agent_id)
