"""Mission repository — ``Mission`` rows."""

from __future__ import annotations

from app.repositories.base import BaseRepository
from infra.models.mission import Mission


class MissionRepository(BaseRepository):
    """Data access for missions. No commit here — services own it."""

    def get(self, mission_id: str) -> Mission | None:  # type: ignore[override]
        return self.db.get(Mission, mission_id)

    def list(self) -> list[Mission]:
        return self.db.query(Mission).order_by(Mission.id).all()

    def add(self, mission: Mission) -> Mission:  # type: ignore[override]
        self.db.add(mission)
        return mission

    def delete(self, mission: Mission) -> None:  # type: ignore[override]
        self.db.delete(mission)
