"""Agent repositories — ``Agent`` and ``AgentVersion`` rows."""

from __future__ import annotations

from app.repositories.base import BaseRepository
from infra.models.mission import Agent, AgentVersion


class AgentRepository(BaseRepository):
    """Data access for agents. No commit here — services own it."""

    def get(self, agent_id: str) -> Agent | None:  # type: ignore[override]
        return self.db.get(Agent, agent_id)

    def list(self) -> list[Agent]:
        return self.db.query(Agent).order_by(Agent.id).all()

    def add(self, agent: Agent) -> Agent:  # type: ignore[override]
        self.db.add(agent)
        return agent

    def delete(self, agent: Agent) -> None:  # type: ignore[override]
        self.db.delete(agent)


class AgentVersionRepository(BaseRepository):
    """Data access for agent versions. No commit here — services own it."""

    def get_active(self, agent_id: str) -> AgentVersion | None:
        return (
            self.db.query(AgentVersion)
            .filter_by(agent_id=agent_id, is_active=True)
            .first()
        )

    def get_version(
        self, agent_id: str, version: int
    ) -> AgentVersion | None:
        return (
            self.db.query(AgentVersion)
            .filter_by(agent_id=agent_id, version=version)
            .first()
        )

    def list_versions(self, agent_id: str) -> list[AgentVersion]:
        return (
            self.db.query(AgentVersion)
            .filter_by(agent_id=agent_id)
            .order_by(AgentVersion.version.desc())
            .all()
        )

    def max_version_number(self, agent_id: str) -> int | None:
        """Highest version number for one agent, or None when it has none."""
        row = (
            self.db.query(AgentVersion.version)
            .filter_by(agent_id=agent_id)
            .order_by(AgentVersion.version.desc())
            .first()
        )
        return row[0] if row else None

    def count_for_agent(self, agent_id: str) -> int:
        """How many versions one agent has (0 when it has none)."""
        return (
            self.db.query(AgentVersion)
            .filter(AgentVersion.agent_id == agent_id)
            .count()
        )

    def add(self, version: AgentVersion) -> AgentVersion:  # type: ignore[override]
        self.db.add(version)
        return version
