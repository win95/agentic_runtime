"""Session repository — execution rows read as sessions."""

from __future__ import annotations

from sqlalchemy import func

from app.repositories.base import BaseRepository
from infra.models.execution import Execution
from runtime.session_history import TERMINAL_STATUSES


class SessionRepository(BaseRepository):
    """Grouped execution reads for one session / one user. Read-only."""

    def list_for_session(self, session_id: str) -> list[Execution]:
        """All executions in one session, oldest first (conversation order)."""
        return (
            self.db.query(Execution)
            .filter(Execution.session_id == session_id)
            .order_by(Execution.created_at.asc(), Execution.id.asc())
            .all()
        )

    def first_for_session(self, session_id: str) -> Execution | None:
        """The session's first execution (defines its mission + agent)."""
        return (
            self.db.query(Execution)
            .filter(Execution.session_id == session_id)
            .order_by(Execution.created_at.asc(), Execution.id.asc())
            .first()
        )

    def distinct_owners(self, session_id: str) -> set[str | None]:
        """Distinct ``user_id`` values among a session's executions."""
        return {
            row[0]
            for row in self.db.query(Execution.user_id)
            .filter(Execution.session_id == session_id)
            .distinct()
            .all()
        }

    def list_user_sessions(self, user_id: str) -> list[tuple]:
        """Per-(session, mission) aggregates for one user, newest first."""
        return (
            self.db.query(
                Execution.session_id,
                Execution.mission_id,
                func.count(Execution.id),
                func.max(Execution.created_at),
            )
            .filter(Execution.user_id == user_id)
            .filter(Execution.session_id.isnot(None))
            .group_by(Execution.session_id, Execution.mission_id)
            .order_by(func.max(Execution.created_at).desc())
            .all()
        )

    def list_prior_turns(
        self,
        session_id: str,
        exclude_execution_id: str,
        user_id: str | None = None,
        *,
        mission_runtime_id: str | None = None,
    ) -> list[Execution]:
        """Terminal executions of a session, oldest first, excluding one."""
        query = (
            self.db.query(Execution)
            .filter(Execution.session_id == session_id)
            .filter(Execution.id != exclude_execution_id)
            .filter(Execution.status.in_(TERMINAL_STATUSES))
        )
        if mission_runtime_id is not None:
            query = query.filter(Execution.mission_runtime_id == mission_runtime_id)
        if user_id is not None:
            query = query.filter((Execution.user_id.is_(None)) | (Execution.user_id == user_id))
        return query.order_by(Execution.created_at.asc(), Execution.id.asc()).all()
