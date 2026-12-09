"""Async session-guest-scope repository — ``SessionGuestScope`` rows."""

from __future__ import annotations

from sqlalchemy import select

from app.models.session import SessionGuestScope
from app.repositories.async_base import AsyncBaseRepository


class AsyncSessionGuestScopeRepository(AsyncBaseRepository):
    """Data access for session -> guest bindings. No commit here."""

    async def get_by_session(self, session_id: str) -> SessionGuestScope | None:
        result = await self.db.execute(
            select(SessionGuestScope).where(
                SessionGuestScope.session_id == session_id
            )
        )
        return result.scalars().one_or_none()

    def add(self, row: SessionGuestScope) -> SessionGuestScope:  # type: ignore[override]
        self.db.add(row)
        return row
