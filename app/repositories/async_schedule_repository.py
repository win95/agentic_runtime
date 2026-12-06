"""Async schedule repository — ``Schedule`` rows.

Async mirror of ``app.repositories.schedule_repository``: same methods
and semantics, ``select()`` / Core ``update()``-free reads only.
No commit here — services own it.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select

from app.models.schedule import Schedule
from app.repositories.async_base import AsyncBaseRepository


class AsyncScheduleRepository(AsyncBaseRepository):
    """Data access for schedules. No commit here — services own it."""

    async def get(self, schedule_id: str) -> Schedule | None:  # type: ignore[override]
        return await self.db.get(Schedule, schedule_id)

    async def list(self) -> list[Schedule]:
        result = await self.db.execute(select(Schedule).order_by(Schedule.id))
        return list(result.scalars().all())

    def add(self, schedule: Schedule) -> Schedule:  # type: ignore[override]
        self.db.add(schedule)
        return schedule

    async def delete(self, schedule: Schedule) -> None:  # type: ignore[override]
        await self.db.delete(schedule)

    async def count_for_mission(self, mission_id: str) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(Schedule)
            .where(Schedule.mission_id == mission_id)
        )
        return result.scalar_one()

    async def list_due(self, now: datetime) -> list[Schedule]:
        """Enabled schedules whose ``next_run_at`` is set and in the past."""
        result = await self.db.execute(
            select(Schedule)
            .where(
                Schedule.enabled.is_(True),
                Schedule.next_run_at.is_not(None),
                Schedule.next_run_at <= now,
            )
            .order_by(Schedule.next_run_at)
        )
        return list(result.scalars().all())
