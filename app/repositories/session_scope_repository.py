"""Session-guest-scope repository — ``SessionGuestScope`` rows."""

from __future__ import annotations

from app.models.session import SessionGuestScope
from app.repositories.base import BaseRepository


class SessionGuestScopeRepository(BaseRepository):
    """Data access for session -> guest bindings. No commit here."""

    def get_by_session(self, session_id: str) -> SessionGuestScope | None:
        return (
            self.db.query(SessionGuestScope)
            .filter(SessionGuestScope.session_id == session_id)
            .one_or_none()
        )

    def add(self, row: SessionGuestScope) -> SessionGuestScope:  # type: ignore[override]
        self.db.add(row)
        return row
