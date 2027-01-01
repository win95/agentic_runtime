"""Async mission repository — ``Mission`` rows."""

from __future__ import annotations

from sqlalchemy import select

from app.repositories.async_base import AsyncBaseRepository
from infra.models.mission import Mission


class AsyncMissionRepository(AsyncBaseRepository):
    """Data access for missions. No commit here — services own it."""

    async def get(self, mission_id: str) -> Mission | None:  # type: ignore[override]
        return await self.db.get(Mission, mission_id)

    async def list(self) -> list[Mission]:
        result = await self.db.execute(
            select(Mission).order_by(Mission.id)
        )
        return list(result.scalars().all())

    def add(self, mission: Mission) -> Mission:  # type: ignore[override]
        self.db.add(mission)
        return mission

    async def delete(self, mission: Mission) -> None:  # type: ignore[override]
        await self.db.delete(mission)
