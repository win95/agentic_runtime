"""Async execution repositories — ``Execution`` and ``ExecutionResult`` rows.

Async mirror of ``app.repositories.execution_repository``: same methods,
same semantics, ``select()`` / Core ``update()`` API only. No commit
here — services own it.

The two bulk writes keep their exact pre-repository semantics:
``try_claim`` is the atomic QUEUED -> RUNNING bulk update (the service
checks the rows-affected count and commits or rolls back), and
``upsert_fast_answer_turn`` keeps the dialect-split ``ON CONFLICT``
upserts (Postgres live, SQLite in tests).

Differences from the sync path (all deliberate, all documented here):
- Bulk updates use Core ``update()`` via ``await db.execute(...)``
  instead of legacy ``Query.update(..., synchronize_session=False)``.
  Like the sync version, in-session objects are NOT refreshed by the
  bulk update; the service re-reads or commits as before.
- The Postgres dialect branch of ``upsert_fast_answer_turn`` cannot be
  live-verified on this VM (no Postgres here); only the SQLite branch
  is exercised by the Phase 5a probe. A live smoke on tran's machine
  is required before merge.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.sql.dml import Insert

from app.models.execution import Execution, ExecutionResult
from app.repositories.async_base import AsyncBaseRepository


class AsyncExecutionRepository(AsyncBaseRepository):
    """Data access for executions. No commit here — services own it."""

    async def get(self, execution_id: str) -> Execution | None:  # type: ignore[override]
        return await self.db.get(Execution, execution_id)

    def add(self, execution: Execution) -> Execution:  # type: ignore[override]
        self.db.add(execution)
        return execution

    async def list(
        self,
        limit: int = 50,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> list[Execution]:
        """Executions, newest first, optionally narrowed by session/user."""
        stmt = select(Execution)
        if session_id is not None:
            stmt = stmt.where(Execution.session_id == session_id)
        if user_id is not None:
            stmt = stmt.where(Execution.user_id == user_id)
        result = await self.db.execute(
            stmt.order_by(Execution.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def count_for_mission(self, mission_id: str) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(Execution)
            .where(Execution.mission_id == mission_id)
        )
        return result.scalar_one()

    async def try_claim(self, execution_id: str, now: datetime) -> int:
        """Atomically move QUEUED -> RUNNING. Returns rows affected."""
        result = await self.db.execute(
            update(Execution)
            .where(
                Execution.id == execution_id,
                Execution.status == "QUEUED",
            )
            .values(
                status="RUNNING",
                started_at=now,
                updated_at=now,
            )
        )
        return result.rowcount

    async def list_stale_running(
        self, cutoff: datetime, limit: int = 50
    ) -> list[Execution]:
        """RUNNING rows started before ``cutoff``, oldest first."""
        result = await self.db.execute(
            select(Execution)
            .where(
                Execution.status == "RUNNING",
                Execution.started_at.isnot(None),
                Execution.started_at < cutoff,
            )
            .order_by(Execution.started_at.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def upsert_fast_answer_turn(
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
        the session dialect, as on the sync path.
        """
        # One upsert dialect per backend (Postgres live, SQLite in
        # tests); both spell ON CONFLICT DO UPDATE the same way.
        if dialect_insert is None:
            dialect_insert = (
                pg_insert
                if self.db.get_bind().dialect.name == "postgresql"
                else sqlite_insert
            )
        await self.db.execute(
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
        await self.db.execute(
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


class AsyncExecutionResultRepository(AsyncBaseRepository):
    """Data access for execution results. No commit here."""

    async def get_result(self, execution_id: str) -> ExecutionResult | None:
        result = await self.db.execute(
            select(ExecutionResult).where(
                ExecutionResult.execution_id == execution_id
            )
        )
        return result.scalars().first()

    async def get_results_for_execution_ids(
        self, execution_ids: list[str]
    ) -> dict[str, ExecutionResult]:
        """Results for many executions in ONE query (``IN (...)``).

        This is the N+1 fix for ``load_session_history``: one query
        for the executions plus one for their results, instead of one
        result query per execution. Returns ``{execution_id: result}``.
        """
        if not execution_ids:
            return {}
        result = await self.db.execute(
            select(ExecutionResult).where(
                ExecutionResult.execution_id.in_(execution_ids)
            )
        )
        rows = result.scalars().all()
        return {row.execution_id: row for row in rows}
