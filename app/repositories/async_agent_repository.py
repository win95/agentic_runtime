"""Async agent repositories — ``Agent`` and ``AgentVersion`` rows.

Async mirror of ``app.repositories.agent_repository``: same methods and
semantics (``max_version_number`` returns ``int | None``), ``select()``
API only. No commit here — services own it.
"""

from __future__ import annotations

from sqlalchemy import func, select

from app.models.mission import Agent, AgentVersion
from app.repositories.async_base import AsyncBaseRepository


class AsyncAgentRepository(AsyncBaseRepository):
    """Data access for agents. No commit here — services own it."""

    async def get(self, agent_id: str) -> Agent | None:  # type: ignore[override]
        return await self.db.get(Agent, agent_id)

    async def list(self) -> list[Agent]:
        result = await self.db.execute(select(Agent).order_by(Agent.id))
        return list(result.scalars().all())

    def add(self, agent: Agent) -> Agent:  # type: ignore[override]
        self.db.add(agent)
        return agent

    async def delete(self, agent: Agent) -> None:  # type: ignore[override]
        await self.db.delete(agent)


class AsyncAgentVersionRepository(AsyncBaseRepository):
    """Data access for agent versions. No commit here — services own it."""

    async def get_active(self, agent_id: str) -> AgentVersion | None:
        result = await self.db.execute(
            select(AgentVersion).filter_by(agent_id=agent_id, is_active=True)
        )
        return result.scalars().first()

    async def get_version(
        self, agent_id: str, version: int
    ) -> AgentVersion | None:
        result = await self.db.execute(
            select(AgentVersion).filter_by(agent_id=agent_id, version=version)
        )
        return result.scalars().first()

    async def list_versions(self, agent_id: str) -> list[AgentVersion]:
        result = await self.db.execute(
            select(AgentVersion)
            .filter_by(agent_id=agent_id)
            .order_by(AgentVersion.version.desc())
        )
        return list(result.scalars().all())

    async def max_version_number(self, agent_id: str) -> int | None:
        """Highest version number for one agent, or None when it has none."""
        result = await self.db.execute(
            select(AgentVersion.version)
            .filter_by(agent_id=agent_id)
            .order_by(AgentVersion.version.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def count_for_agent(self, agent_id: str) -> int:
        """How many versions one agent has (0 when it has none)."""
        result = await self.db.execute(
            select(func.count())
            .select_from(AgentVersion)
            .where(AgentVersion.agent_id == agent_id)
        )
        return result.scalar_one()

    def add(self, version: AgentVersion) -> AgentVersion:  # type: ignore[override]
        self.db.add(version)
        return version
