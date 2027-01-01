"""Async tool repository — ``Tool`` metadata rows."""

from __future__ import annotations

from sqlalchemy import select

from app.repositories.async_base import AsyncBaseRepository
from infra.models.catalog import Tool


class AsyncToolRepository(AsyncBaseRepository):
    """Data access for tool metadata rows. Read-only — no commit here."""

    async def list(self) -> list[Tool]:
        result = await self.db.execute(select(Tool).order_by(Tool.name))
        return list(result.scalars().all())
