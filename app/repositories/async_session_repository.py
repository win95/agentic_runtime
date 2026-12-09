"""Async session repository — execution rows read as sessions.

Async mirror of ``app.repositories.session_repository``: same methods,
same semantics, ``select()`` API only. Read-only.

A session has no row of its own: it is the set of executions sharing
a ``session_id``. This repository owns those grouped reads.

One return-type note: ``list_user_sessions`` returns ``list[Row]``
from ``result.all()`` on the async path (the sync path returns the
``Query.all()`` list of row tuples). Both are indexable tuples
``(session_id, mission_id, count, last_created_at)``; the service
maps them positionally, so the shape is unchanged.

D5 documented exception: this module imports ``TERMINAL_STATUSES``
from ``runtime.session_history`` — the terminal-status set is defined
with the history renderer in ``runtime/``. No NEW cross-boundary
imports were added in Phase 5b.
"""

from __future__ import annotations

from sqlalchemy import func, select

from app.models.execution import Execution
from app.repositories.async_base import AsyncBaseRepository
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
        """Per-(session, mission) aggregates for one user, newest first.

        Returns raw rows ``(session_id, mission_id, count,
        last_created_at)``; the service maps them to dicts.
        """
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
        """Terminal executions of a session, oldest first, excluding one.

        Only TERMINAL executions count (QUEUED / RUNNING rows are still
        in flight). ``user_id`` scopes the load to the caller's own
        turns plus pre-user (NULL-owner) rows; None means unfiltered.

        Phase 4 (D8): ``mission_runtime_id`` narrows the load to one
        runtime generation — turns of another generation in the same
        session (e.g. after an F5 expiry) are NOT shown. Only rows
        stamped with that runtime match; pre-phase-4 rows (NULL
        runtime id) are excluded from a filtered load, so they never
        leak across generations.
        """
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
