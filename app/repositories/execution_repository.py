"""Execution repositories — ``Execution`` and ``ExecutionResult`` rows."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.sql.dml import Insert

from app.models.execution import Execution, ExecutionResult
from app.repositories.base import BaseRepository


class ExecutionRepository(BaseRepository):
    """Data access for executions. No commit here — services own it.

    The two bulk writes keep their exact pre-repository semantics:
    ``try_claim`` is the atomic QUEUED -> RUNNING bulk update (the
    service checks the rows-affected count and commits or rolls
    back), and ``upsert_fast_answer_turn`` keeps the dialect-split
    ``ON CONFLICT`` upserts (Postgres live, SQLite in tests).
    """

    def get(self, execution_id: str) -> Execution | None:  # type: ignore[override]
        return self.db.get(Execution, execution_id)

    def add(self, execution: Execution) -> Execution:  # type: ignore[override]
        self.db.add(execution)
        return execution

    def list(
        self,
        limit: int = 50,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> list[Execution]:
        """Executions, newest first, optionally narrowed by session/user."""
        query = self.db.query(Execution)
        if session_id is not None:
            query = query.filter(Execution.session_id == session_id)
        if user_id is not None:
            query = query.filter(Execution.user_id == user_id)
        return query.order_by(Execution.created_at.desc()).limit(limit).all()

    def count_for_mission(self, mission_id: str) -> int:
        return (
            self.db.query(Execution)
            .filter(Execution.mission_id == mission_id)
            .count()
        )

    def try_claim(self, execution_id: str, now: datetime) -> int:
        """Atomically move QUEUED -> RUNNING. Returns rows affected."""
        return (
            self.db.query(Execution)
            .filter(
                Execution.id == execution_id,
                Execution.status == "QUEUED",
            )
            .update(
                {
                    "status": "RUNNING",
                    "started_at": now,
                    "updated_at": now,
                },
                synchronize_session=False,
            )
        )

    def list_stale_running(
        self, cutoff: datetime, limit: int = 50
    ) -> list[Execution]:
        """RUNNING rows started before ``cutoff``, oldest first."""
        return (
            self.db.query(Execution)
            .filter(
                Execution.status == "RUNNING",
                Execution.started_at.isnot(None),
                Execution.started_at < cutoff,
            )
            .order_by(Execution.started_at.asc())
            .limit(limit)
            .all()
        )

    def upsert_fast_answer_turn(
        self,
        *,
        execution_id: str,
        mission_id: str,
        mission_version: int,
        agent_id: str | None,
        session_id: str,
        user_id: str | None,
        input_data: dict,
        result_id: str,
        reply: str,
        now: datetime,
        dialect_insert: Callable[[type[Any]], Insert] | None = None,
    ) -> None:
        """Upsert one fast_answer/clarify turn as a terminal Execution
        plus its ``{"answer": reply}`` result. No commit — the service
        commits (or rolls back, best-effort) around this call.

        ``dialect_insert`` is the ``insert`` function for the backend
        (Postgres live, SQLite in tests). None resolves it here from
        the session dialect, as before; the service passes its own
        resolution so the dialect function stays patchable at the
        service module (``tests/test_router_fast_answer_history.py``
        fault-injects ``execution_service.sqlite_insert``)."""
        # One upsert dialect per backend (Postgres live, SQLite in
        # tests); both spell ON CONFLICT DO UPDATE the same way.
        if dialect_insert is None:
            dialect_insert = (
                pg_insert
                if self.db.get_bind().dialect.name == "postgresql"
                else sqlite_insert
            )
        self.db.execute(
            dialect_insert(Execution)
            .values(
                id=execution_id,
                mission_id=mission_id,
                mission_version=mission_version,
                agent_id=agent_id,
                session_id=session_id,
                user_id=user_id,
                input=input_data,
                status="SUCCEEDED",
                started_at=now,
                finished_at=now,
            )
            .on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "input": input_data,
                    "status": "SUCCEEDED",
                    "error": None,
                    "started_at": now,
                    "finished_at": now,
                    "updated_at": now,
                },
            )
        )
        self.db.execute(
            dialect_insert(ExecutionResult)
            .values(
                id=result_id,
                execution_id=execution_id,
                output={"answer": reply},
                evidence=[],
            )
            .on_conflict_do_update(
                index_elements=["execution_id"],
                set_={"output": {"answer": reply}, "evidence": []},
            )
        )


class ExecutionResultRepository(BaseRepository):
    """Data access for execution results. No commit here."""

    def get_result(self, execution_id: str) -> ExecutionResult | None:
        return (
            self.db.query(ExecutionResult)
            .filter(ExecutionResult.execution_id == execution_id)
            .first()
        )

    def get_results_for_execution_ids(
        self, execution_ids: list[str]
    ) -> dict[str, ExecutionResult]:
        """Results for many executions in ONE query (``IN (...)``).

        This is the N+1 fix for ``load_session_history``: one query
        for the executions plus one for their results, instead of one
        result query per execution. Returns ``{execution_id: result}``.
        """
        if not execution_ids:
            return {}
        rows = (
            self.db.query(ExecutionResult)
            .filter(ExecutionResult.execution_id.in_(execution_ids))
            .all()
        )
        return {row.execution_id: row for row in rows}
