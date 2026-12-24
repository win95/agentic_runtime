"""Async session-sandbox repository — ``SessionSandbox`` rows."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select

from app.repositories.async_base import AsyncBaseRepository
from infra.models.session import SessionSandbox


class AsyncSessionSandboxRepository(AsyncBaseRepository):
    """Data access for session -> sandbox mappings. No commit here."""

    async def get(self, session_id: str) -> SessionSandbox | None:  # type: ignore[override]
        return await self.db.get(SessionSandbox, session_id)

    def add(self, row: SessionSandbox) -> SessionSandbox:  # type: ignore[override]
        self.db.add(row)
        return row

    async def list_idle_active(self, cutoff: datetime) -> list[SessionSandbox]:
        """Active sandboxes idle longer than ``cutoff``."""
        result = await self.db.execute(
            select(SessionSandbox).where(
                SessionSandbox.status == "active",
                SessionSandbox.last_used_at < cutoff,
            )
        )
        return list(result.scalars().all())
