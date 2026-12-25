"""Async session repository — execution rows read as sessions."""

from __future__ import annotations

from sqlalchemy import func, select

from app.repositories.async_base import AsyncBaseRepository
from infra.models.execution import Execution
from runtime.session_history import TERMINAL_STATUSES


class AsyncSessionRepository(AsyncBaseRepository):
    """Grouped execution reads for one session / one user. Read-only."""

    async def list_for_session(self, session_id: str) -> list[Execution]:
        """All executions in one session, oldest first (conversation order)."""
        result = await self.db.execute(
            select(Execution)
            .where(Execution.session_id == session_id)
            .order_by(Execution.created_at.asc(), Execution.id.asc())
        )
        return list(result.scalars().all())

    async def first_for_session(self, session_id: str) -> Execution | None:
        """The session's first execution (defines its mission + agent)."""
        result = await self.db.execute(
            select(Execution)
            .where(Execution.session_id == session_id)
            .order_by(Execution.created_at.asc(), Execution.id.asc())
            .limit(1)
        )
        return result.scalars().first()

    async def distinct_owners(self, session_id: str) -> set[str | None]:
        """Distinct ``user_id`` values among a session's executions."""
        result = await self.db.execute(
            select(Execution.user_id).where(Execution.session_id == session_id).distinct()
        )
        return {row for row in result.scalars().all()}

    async def list_user_sessions(self, user_id: str) -> list[tuple]:
        """Per-(session, mission) aggregates for one user, newest first."""
        result = await self.db.execute(
            select(
                Execution.session_id,
                Execution.mission_id,
                func.count(Execution.id),
                func.max(Execution.created_at),
            )
            .where(Execution.user_id == user_id)
            .where(Execution.session_id.isnot(None))
            .group_by(Execution.session_id, Execution.mission_id)
            .order_by(func.max(Execution.created_at).desc())
        )
        return list(result.all())

    async def list_prior_turns(
        self,
        session_id: str,
        exclude_execution_id: str,
        user_id: str | None = None,
        *,
        mission_runtime_id: str | None = None,
    ) -> list[Execution]:
        """Terminal executions of a session, oldest first, excluding one."""
        stmt = (
            select(Execution)
            .where(Execution.session_id == session_id)
            .where(Execution.id != exclude_execution_id)
            .where(Execution.status.in_(TERMINAL_STATUSES))
        )
        if mission_runtime_id is not None:
            stmt = stmt.where(Execution.mission_runtime_id == mission_runtime_id)
        if user_id is not None:
            stmt = stmt.where((Execution.user_id.is_(None)) | (Execution.user_id == user_id))
        result = await self.db.execute(
            stmt.order_by(Execution.created_at.asc(), Execution.id.asc())
        )
        return list(result.scalars().all())
