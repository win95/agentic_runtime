"""Session-sandbox repository — ``SessionSandbox`` rows."""

from __future__ import annotations

from datetime import datetime

from app.repositories.base import BaseRepository
from infra.models.session import SessionSandbox


class SessionSandboxRepository(BaseRepository):
    """Data access for session -> sandbox mappings. No commit here."""

    def get(self, session_id: str) -> SessionSandbox | None:  # type: ignore[override]
        return self.db.get(SessionSandbox, session_id)

    def add(self, row: SessionSandbox) -> SessionSandbox:  # type: ignore[override]
        self.db.add(row)
        return row

    def list_idle_active(self, cutoff: datetime) -> list[SessionSandbox]:
        """Active sandboxes idle longer than ``cutoff``."""
        return (
            self.db.query(SessionSandbox)
            .filter(
                SessionSandbox.status == "active",
                SessionSandbox.last_used_at < cutoff,
            )
            .all()
        )
