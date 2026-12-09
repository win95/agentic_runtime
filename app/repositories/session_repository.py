"""Session repository — execution rows read as sessions.

A session has no row of its own: it is the set of executions sharing
a ``session_id``. This repository owns those grouped reads.

D5 documented exception: this module imports ``TERMINAL_STATUSES``
from ``runtime.session_history`` — the terminal-status set is defined
with the history renderer in ``runtime/``. No NEW cross-boundary
imports were added in Phase 5b.
"""

from __future__ import annotations

from sqlalchemy import func

from app.models.execution import Execution
from app.repositories.base import BaseRepository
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
        """Per-(session, mission) aggregates for one user, newest first.

        Returns raw rows ``(session_id, mission_id, count,
        last_created_at)``; the service maps them to dicts.
        """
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
        """Terminal executions of a session, oldest first, excluding one.

        Only TERMINAL executions count (QUEUED / RUNNING rows are still
        in flight). ``user_id`` scopes the load to the caller's own
        turns plus pre-user (NULL-owner) rows; None means unfiltered.

        Phase 4 (D8): ``mission_runtime_id`` narrows the load to one
        runtime generation (same contract as the async twin).
        """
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
