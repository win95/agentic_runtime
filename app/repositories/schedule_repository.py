"""Schedule repository — ``Schedule`` rows."""

from __future__ import annotations

from datetime import datetime

from app.repositories.base import BaseRepository
from infra.models.schedule import Schedule


class ScheduleRepository(BaseRepository):
    """Data access for schedules. No commit here — services own it."""

    def get(self, schedule_id: str) -> Schedule | None:  # type: ignore[override]
        return self.db.get(Schedule, schedule_id)

    def list(self) -> list[Schedule]:
        return self.db.query(Schedule).order_by(Schedule.id).all()

    def add(self, schedule: Schedule) -> Schedule:  # type: ignore[override]
        self.db.add(schedule)
        return schedule

    def delete(self, schedule: Schedule) -> None:  # type: ignore[override]
        self.db.delete(schedule)

    def count_for_mission(self, mission_id: str) -> int:
        return (
            self.db.query(Schedule)
            .filter(Schedule.mission_id == mission_id)
            .count()
        )

    def list_due(self, now: datetime) -> list[Schedule]:
        """Enabled schedules whose ``next_run_at`` is set and in the past."""
        return (
            self.db.query(Schedule)
            .filter(
                Schedule.enabled.is_(True),
                Schedule.next_run_at.is_not(None),
                Schedule.next_run_at <= now,
            )
            .order_by(Schedule.next_run_at)
            .all()
        )
