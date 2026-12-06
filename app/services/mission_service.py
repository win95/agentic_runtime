"""Mission service — CRUD over Mission config rows.

A Mission is a versioned configuration document. The service stores the
latest version per mission id; `get_mission` is what the execution path
uses (it snapshots the version into the Execution row).

Phase 5b (D1b): the implementations are async (``<name>_async``, taking
an ``AsyncSession`` and using the async repositories from Phase 5a).
Every public function keeps its sync name + signature as a thin
sync-compat wrapper around the async implementation, so ``runtime/``,
the worker, ``seeds/``/``scripts/`` and the tests keep calling it
synchronously. A wrapper runs the async implementation on a fresh
``AsyncSession`` in a worker thread (``app.services._sync_compat``);
the ``db`` argument it receives is accepted for call-site
compatibility and ignored — the implementation never sees the
caller's session. Consequence (documented, verified by the Phase 5b
shared-cache probe): a wrapper cannot see UNCOMMITTED state on the
caller's session; callers must commit first. Committed state is
always visible (both engines share one database).
"""

from __future__ import annotations

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.mission import Mission
from app.repositories.async_execution_repository import AsyncExecutionRepository
from app.repositories.async_mission_repository import AsyncMissionRepository
from app.repositories.async_schedule_repository import AsyncScheduleRepository
from app.services._sync_compat import run_sync_service


class MissionAlreadyExistsError(ValueError):
    """A mission with this id already exists. The API maps this to 409
    Conflict; use update (upsert) to change it."""

    def __init__(self, mission_id: str):
        super().__init__(f"Mission {mission_id} already exists")
        self.mission_id = mission_id


class MissionHasExecutionsError(Exception):
    """A mission with executions cannot be deleted (would break the
    executions_mission_id_fkey foreign key and destroy run history).

    The API maps this to 409 Conflict; callers should delete or archive
    the executions first if the mission really must go.
    """

    def __init__(self, mission_id: str, execution_count: int):
        super().__init__(
            f"Mission {mission_id} has {execution_count} execution(s)"
        )
        self.mission_id = mission_id
        self.execution_count = execution_count


class MissionHasSchedulesError(Exception):
    """A mission with schedules cannot be deleted (would break the
    schedules_mission_id_fkey foreign key). The API maps this to 409
    Conflict; delete the schedules first if the mission really must go.
    """

    def __init__(self, mission_id: str, schedule_count: int):
        super().__init__(
            f"Mission {mission_id} has {schedule_count} schedule(s)"
        )
        self.mission_id = mission_id
        self.schedule_count = schedule_count


async def create_mission_async(db: AsyncSession, data: dict) -> Mission:
    """Insert a mission. Raises MissionAlreadyExistsError (409) when the
    id is taken — the pre-check gives the friendly error and the
    IntegrityError catch below is the safety net for a concurrent
    insert between the check and the commit."""
    if await AsyncMissionRepository(db).get(data["id"]) is not None:
        raise MissionAlreadyExistsError(data["id"])
    mission = Mission(**data)
    AsyncMissionRepository(db).add(mission)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise MissionAlreadyExistsError(data["id"]) from None
    await db.refresh(mission)
    return mission


def create_mission(db: Session, data: dict) -> Mission:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(create_mission_async, db, data)


async def upsert_mission_async(db: AsyncSession, data: dict) -> Mission:
    """Insert or replace the mission with the same id (used by seed loading)."""
    existing = await AsyncMissionRepository(db).get(data["id"])
    if existing is None:
        return await create_mission_async(db, data)
    for key, value in data.items():
        setattr(existing, key, value)
    await db.commit()
    await db.refresh(existing)
    return existing


def upsert_mission(db: Session, data: dict) -> Mission:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(upsert_mission_async, db, data)


async def list_missions_async(db: AsyncSession) -> list[Mission]:
    return await AsyncMissionRepository(db).list()


def list_missions(db: Session) -> list[Mission]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_missions_async, db)


async def get_mission_async(db: AsyncSession, mission_id: str) -> Mission | None:
    return await AsyncMissionRepository(db).get(mission_id)


def get_mission(db: Session, mission_id: str) -> Mission | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_mission_async, db, mission_id)


async def delete_mission_async(db: AsyncSession, mission_id: str) -> bool:
    """Delete a mission. Returns False when it does not exist.

    Raises MissionHasExecutionsError (mapped to 409 by the router) when
    the mission still has executions, and MissionHasSchedulesError when
    it still has schedules (same 409 mapping). The count checks run
    first so the failure is deterministic on every backend (SQLite does
    not enforce foreign keys by default); the IntegrityError catch below
    is the safety net for an execution or schedule created between the
    check and the commit.
    """
    mission = await AsyncMissionRepository(db).get(mission_id)
    if mission is None:
        return False
    execution_count = await AsyncExecutionRepository(db).count_for_mission(mission_id)
    if execution_count > 0:
        raise MissionHasExecutionsError(mission_id, execution_count)
    schedule_count = await AsyncScheduleRepository(db).count_for_mission(mission_id)
    if schedule_count > 0:
        raise MissionHasSchedulesError(mission_id, schedule_count)
    await AsyncMissionRepository(db).delete(mission)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        count = await AsyncExecutionRepository(db).count_for_mission(mission_id)
        if count > 0:
            raise MissionHasExecutionsError(mission_id, count) from None
        scount = await AsyncScheduleRepository(db).count_for_mission(mission_id)
        if scount > 0:
            raise MissionHasSchedulesError(mission_id, scount) from None
        raise
    return True


def delete_mission(db: Session, mission_id: str) -> bool:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(delete_mission_async, db, mission_id)


def mission_to_dict(mission: Mission) -> dict:
    """Plain-dict snapshot of a mission (stored on the Execution row and
    passed to the LangGraph runtime — the graph never reads the DB for the
    mission definition itself). Pure (no DB) — stays sync."""
    return {
        "mission_id": mission.id,
        "name": mission.name,
        "version": mission.version,
        "objective": mission.objective,
        "input_schema": mission.input_schema or {},
        "output_schema": mission.output_schema or {},
        "execution": mission.execution_config or {},
        "capabilities": mission.capabilities or [],
        "agent_id": mission.agent_id,
    }
