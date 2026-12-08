"""Admin tools (Layer 5) — administer the agentic-runtime platform itself.

Read tools inspect the platform (executions, missions, agents, dependency
health). Write tools manage it (save/delete missions, dispatch
and cancel executions). Every tool here is registered with
``capability="system_admin"`` and ``permission="admin"``: the registry
permission check (``runtime/tools/registry.py``) only hands them to a
mission whose capabilities include ``system_admin`` — the ``fault_analysis``
mission never sees them.

Implementations delegate to ``app.services`` (never raw SQL, never HTTP
calls to this same API). Write tools never raise: failures come back as
structured ``{"error": ...}`` / ``{"refused": ...}`` results. Destructive
tools (``delete_mission``, ``cancel_execution``) act only on the exact id
given in the input.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from langchain_core.tools import tool

from app.core.db import AsyncSessionLocal
from app.services import execution_service, mission_service
from runtime.tools.registry import registry

logger = logging.getLogger(__name__)


# --- Serializers (rows -> JSON-safe dicts) ---
def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _execution_to_dict(execution) -> dict:
    return {
        "execution_id": execution.id,
        "mission_id": execution.mission_id,
        "mission_version": execution.mission_version,
        "status": execution.status,
        "error": execution.error,
        "created_at": _iso(execution.created_at),
        "started_at": _iso(execution.started_at),
        "finished_at": _iso(execution.finished_at),
    }


def _mission_to_dict(mission) -> dict:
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


def _agent_to_dict(agent) -> dict:
    return {
        "agent_id": agent.id,
        "name": agent.name,
        "provider": agent.provider,
        "model": agent.model,
        "temperature": agent.temperature,
        "allowed_tools": agent.allowed_tools or [],
    }


# --- Read tools ---
# Phase D (R4a): all eight tools are ``async def`` now — their DB work
# runs on the async service impls (``*_async``) over one
# ``AsyncSessionLocal`` session per call, opened on the run's event
# loop. Under ``ainvoke`` langchain awaits the coroutine directly; a
# sync ``.invoke()`` of an async-only tool raises NotImplementedError,
# so sync callers (tests) must use ``ainvoke``. The serializers above
# are pure and unchanged.
@tool
async def get_executions(execution_id: str | None = None, status: str | None = None,
                   mission_id: str | None = None, limit: int = 20,
                   include_result: bool = False) -> dict:
    """Get executions, newest first — or one execution when execution_id is
    given. Optional list filters: status, mission_id, limit (max 50).
    A single execution always carries its result and evidence; a list
    carries them only when include_result is true, so listings stay small."""
    from sqlalchemy import select

    from app import models

    db = AsyncSessionLocal()
    try:
        if execution_id:
            execution = await execution_service.get_execution_async(db, execution_id)
            if execution is None:
                return {"error": "Execution not found", "execution_id": execution_id}
            out = _execution_to_dict(execution)
            result = await execution_service.get_execution_result_async(db, execution_id)
            if result is not None:
                out["result"] = result.output or {}
                out["evidence_count"] = len(result.evidence or [])
                out["evidence"] = result.evidence or []
            else:
                out["result"] = None
                out["evidence_count"] = 0
                out["evidence"] = []
            return out
        limit = max(1, min(int(limit), 50))
        stmt = select(models.Execution).order_by(models.Execution.created_at.desc())
        if status:
            stmt = stmt.where(models.Execution.status == status)
        if mission_id:
            stmt = stmt.where(models.Execution.mission_id == mission_id)
        rows = (await db.execute(stmt.limit(limit))).scalars().all()
        items = [_execution_to_dict(r) for r in rows]
        if include_result:
            for item in items:
                result = await execution_service.get_execution_result_async(
                    db, item["execution_id"]
                )
                if result is not None:
                    item["result"] = result.output or {}
                    item["evidence_count"] = len(result.evidence or [])
                    item["evidence"] = result.evidence or []
                else:
                    item["result"] = None
                    item["evidence_count"] = 0
                    item["evidence"] = []
        return {"executions": items, "count": len(items)}
    finally:
        await db.close()


@tool
async def get_missions(mission_id: str | None = None) -> dict:
    """List all missions (id, name, version, objective, agent, capabilities)
    — or get one mission's full config when mission_id is given."""
    db = AsyncSessionLocal()
    try:
        if mission_id:
            mission = await mission_service.get_mission_async(db, mission_id)
            if mission is None:
                return {"error": "Mission not found", "mission_id": mission_id}
            return _mission_to_dict(mission)
        rows = await mission_service.list_missions_async(db)
        return {"missions": [_mission_to_dict(r) for r in rows], "count": len(rows)}
    finally:
        await db.close()


@tool
async def list_agents(agent_id: str | None = None) -> dict:
    """List all agents (id, name, provider, model, allowed tools) — or one
    agent when agent_id is given."""
    from app.repositories.async_agent_repository import AsyncAgentRepository

    db = AsyncSessionLocal()
    try:
        if agent_id:
            agent = await AsyncAgentRepository(db).get(agent_id)
            if agent is None:
                return {"error": "Agent not found", "agent_id": agent_id}
            return _agent_to_dict(agent)
        rows = await AsyncAgentRepository(db).list()
        return {"agents": [_agent_to_dict(r) for r in rows], "count": len(rows)}
    finally:
        await db.close()


async def _check_database() -> dict:
    from sqlalchemy import text

    db = AsyncSessionLocal()
    try:
        await db.execute(text("SELECT 1"))
        return {"status": "ok", "detail": "SELECT 1 succeeded"}
    except Exception as exc:  # noqa: BLE001 — health is best-effort
        return {"status": "fail", "detail": str(exc)[:200]}
    finally:
        await db.close()


def _check_redis() -> dict:
    """Ping the Celery broker when it is a real Redis URL."""
    from urllib.parse import urlparse

    from app.config import settings

    url = settings.celery_broker_url or ""
    scheme = urlparse(url).scheme
    if scheme not in ("redis", "rediss"):
        return {"status": "skipped", "detail": f"broker {scheme or 'unset'} (not a live Redis)"}
    try:
        import redis

        client = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
        client.ping()
        return {"status": "ok", "detail": "PING succeeded"}
    except Exception as exc:  # noqa: BLE001 — health is best-effort
        return {"status": "fail", "detail": str(exc)[:200]}


def _check_http(name: str, url: str) -> dict:
    """GET a health endpoint with a short timeout. Any HTTP response means up."""
    import urllib.error
    import urllib.request

    try:
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=2) as response:
            return {"status": "ok", "detail": f"HTTP {response.status}"}
    except urllib.error.HTTPError as exc:
        # The server answered (e.g. 404 on a root path) — it is up.
        return {"status": "ok", "detail": f"HTTP {exc.code}"}
    except Exception as exc:  # noqa: BLE001 — health is best-effort
        return {"status": "fail", "detail": f"{name} unreachable: {exc}"[:200]}


@tool
async def system_health() -> dict:
    """Check the health of each platform dependency (DB, Redis, Qdrant,
    MLflow, MinIO). Best-effort per dependency: each is reported ok/fail/
    skipped with its error; this tool never raises.

    The Redis/HTTP checks are sync clients (redis-py, urllib) — they
    run off-loop via ``to_thread`` so the async tool never blocks the
    event loop on a socket.
    """
    from app.config import settings

    checks = {
        "database": await _check_database(),
        "redis": await asyncio.to_thread(_check_redis),
    }
    checks["qdrant"] = await asyncio.to_thread(
        _check_http, "Qdrant", f"{settings.qdrant_url.rstrip('/')}/healthz"
    )
    mlflow_uri = settings.mlflow_tracking_uri or ""
    if mlflow_uri.startswith("http"):
        checks["mlflow"] = await asyncio.to_thread(
            _check_http, "MLflow", mlflow_uri.rstrip("/")
        )
    else:
        checks["mlflow"] = {
            "status": "skipped",
            "detail": f"tracking URI {mlflow_uri or 'unset'} (not an HTTP server)",
        }
    scheme = "https" if settings.minio_secure else "http"
    checks["minio"] = await asyncio.to_thread(
        _check_http,
        "MinIO",
        f"{scheme}://{settings.minio_endpoint}/minio/health/live",
    )
    overall = "ok" if all(c["status"] in ("ok", "skipped") for c in checks.values()) else "degraded"
    return {"overall": overall, "checks": checks}


# --- Write tools ---
@tool
async def save_mission(mission_id: str, name: str | None = None, objective: str | None = None,
                 input_schema: dict | None = None, output_schema: dict | None = None,
                 execution_mode: str | None = None, agent_id: str | None = None,
                 capabilities: list | None = None,
                 on_exists: str = "error") -> dict:
    """Save a mission (create or overwrite). on_exists selects the behaviour
    when the id already exists: "error" (default) refuses with a structured
    error, like the old create_mission; "overwrite" updates the existing
    mission in place, like the old update_mission. When the id does not
    exist yet, a new mission is created: "error" mode requires a name,
    "overwrite" mode defaults the name to the mission id."""
    from sqlalchemy.exc import IntegrityError

    if on_exists not in ("error", "overwrite"):
        return {
            "error": f"on_exists must be 'error' or 'overwrite', got {on_exists!r}",
            "mission_id": mission_id,
        }
    db = AsyncSessionLocal()
    try:
        existing = await mission_service.get_mission_async(db, mission_id)
        if existing is None:
            if on_exists == "error" and not name:
                return {
                    "error": "name is required to create a new mission",
                    "mission_id": mission_id,
                }
            data = {
                "id": mission_id,
                "name": name or mission_id,
                "version": 1,
                "objective": objective or "",
                "input_schema": input_schema or {},
                "output_schema": output_schema or {},
                "execution_config": {"mode": execution_mode or "hybrid", "agent_id": agent_id},
                "capabilities": capabilities or [],
                "agent_id": agent_id,
            }
            try:
                mission = await mission_service.create_mission_async(db, data)
            except mission_service.MissionAlreadyExistsError:
                await db.rollback()
                return {
                    "error": f"Mission {mission_id} already exists",
                    "mission_id": mission_id,
                }
            except IntegrityError:
                await db.rollback()
                return {
                    "error": f"Mission {mission_id} already exists",
                    "mission_id": mission_id,
                }
            return {"created": True, **_mission_to_dict(mission)}
        if on_exists == "error":
            return {
                "error": f"Mission {mission_id} already exists",
                "mission_id": mission_id,
            }
        current = _mission_to_dict(existing)
        execution_config = dict(current["execution"])
        if execution_mode is not None:
            execution_config["mode"] = execution_mode
        if agent_id is not None:
            execution_config["agent_id"] = agent_id

        def _pick(new, old):
            return old if new is None else new

        data = {
            "id": mission_id,
            "name": _pick(name, current["name"]),
            "version": current["version"],
            "objective": _pick(objective, current["objective"]),
            "input_schema": _pick(input_schema, current["input_schema"]),
            "output_schema": _pick(output_schema, current["output_schema"]),
            "execution_config": execution_config,
            "capabilities": _pick(capabilities, current["capabilities"]),
            "agent_id": _pick(agent_id, current["agent_id"]),
        }
        mission = await mission_service.upsert_mission_async(db, data)
        return {"updated": True, **_mission_to_dict(mission)}
    finally:
        await db.close()


@tool
async def delete_mission(mission_id: str) -> dict:
    """Delete a mission. Refused (structured result, no cascade) when the
    mission still has executions or schedules — delete those first."""
    db = AsyncSessionLocal()
    try:
        try:
            deleted = await mission_service.delete_mission_async(db, mission_id)
        except mission_service.MissionHasExecutionsError as exc:
            return {
                "deleted": False,
                "refused": True,
                "reason": f"Mission has {exc.execution_count} execution(s)",
                "execution_count": exc.execution_count,
                "mission_id": mission_id,
            }
        except mission_service.MissionHasSchedulesError as exc:
            return {
                "deleted": False,
                "refused": True,
                "reason": f"Mission has {exc.schedule_count} schedule(s)",
                "schedule_count": exc.schedule_count,
                "mission_id": mission_id,
            }
        if not deleted:
            return {"deleted": False, "error": "Mission not found", "mission_id": mission_id}
        return {"deleted": True, "mission_id": mission_id}
    finally:
        await db.close()


@tool
async def dispatch_execution(mission_id: str, input_data: dict | None = None) -> dict:
    """Create and dispatch a run of a mission. Returns the execution id
    (status QUEUED); the worker runs it asynchronously."""
    db = AsyncSessionLocal()
    try:
        try:
            execution, problems = await execution_service.create_execution_async(
                db, mission_id, input_data or {}
            )
        except Exception as exc:  # noqa: BLE001 — dispatch failure is a result
            return {"error": f"dispatch failed: {exc}", "mission_id": mission_id}
        if execution is None:
            if problems == ["__mission_not_found__"]:
                return {"error": "Mission not found", "mission_id": mission_id}
            # Layer 1 returns full problem strings; the tool's contract
            # keeps missing_fields as the plain field names.
            mission = await mission_service.get_mission_async(db, mission_id)
            required = ((mission.input_schema or {}).get("required", [])
                        if mission is not None else [])
            missing_fields = [f for f in required if f not in (input_data or {})]
            return {
                "error": f"Invalid execution input: {problems}",
                "mission_id": mission_id,
                "missing_fields": missing_fields,
            }
        return {
            "execution_id": execution.id,
            "mission_id": execution.mission_id,
            "status": execution.status,
        }
    finally:
        await db.close()


@tool
async def cancel_execution(execution_id: str) -> dict:
    """Cancel a QUEUED or RUNNING execution. The worker checks the flag
    before starting and after finishing, so a cancelled run never
    overwrites its result. Already-finished executions keep their status."""
    db = AsyncSessionLocal()
    try:
        execution = await execution_service.cancel_execution_async(db, execution_id)
        if execution is None:
            return {"error": "Execution not found", "execution_id": execution_id}
        return {
            "execution_id": execution.id,
            "status": execution.status,
            "cancelled": execution.status == "CANCELLED",
        }
    finally:
        await db.close()


# Register all eight admin tools with their business capability + permission.
# NOTE: create_agent is deliberately NOT here — no agent service exists
# (agents are created directly by the API router), so there is no safe
# service to delegate to.
# Layer 4: the four read tools are read_only=True; the four write tools
# (save/delete mission, dispatch/cancel execution) are
# read_only=False — they are only visible to missions whose capability
# matches, and a human-in-the-loop confirmation step is required
# before a write tool may run unsupervised (the ``request_permission``
# hook in runtime/hooks/builtin.py enforces it on PreToolUse).
registry.register(get_executions, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=True)
registry.register(get_missions, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=True)
registry.register(list_agents, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=True)
registry.register(system_health, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=True)
registry.register(save_mission, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=False,
                  destructive_target_args=("mission_id",))
registry.register(delete_mission, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=False,
                  destructive_target_args=("mission_id",))
registry.register(dispatch_execution, capability="system_admin",
                  permission="admin", timeout_seconds=60, read_only=False)
registry.register(cancel_execution, capability="system_admin",
                  permission="admin", timeout_seconds=30, read_only=False,
                  destructive_target_args=("execution_id",))
