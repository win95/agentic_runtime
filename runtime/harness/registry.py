"""Harness lookups — Postgres ``execution_config.harness`` with seed fallback.

One read path per mission (``load_mission_harness``): db mode reads the
mission row (one SELECT), seed mode its seed file; the parse is cached
per mission and reused while the source key (row ``updated_at`` / file
mtime) is unchanged and younger than the TTL. Every runtime read is
lenient (unknown fields dropped with a warning); strict parsing happens
at seed time only. Async callers run the same code in a thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from typing import Any

from runtime.harness.loader import (
    iter_mission_seed_paths,
    parse_mission_harness_lenient,
    read_mission_seed_file,
    read_seed_harness_raw,
    reset_lenient_warnings_for_tests,
)
from runtime.harness.schema import MissionHarness

logger = logging.getLogger(__name__)

_AGENT_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")

# A mission whose own policy cannot be read fails CLOSED on the
# deepagents built-ins (fs / execute / task) instead of gaining them.
_CLOSED_DENY_TEMPLATE = (
    "Tool '{tool_name}' is unavailable: this mission's harness could not be loaded."
)

_LOCK = threading.Lock()
# mission_id -> (loaded_at, source key, parsed harness). Shared models:
# callers must not mutate them.
_MISSION_CACHE: dict[str, tuple[float, Any, MissionHarness]] = {}
# Content-addressed memo for execution_config.harness snapshots.
_SNAPSHOT_CACHE: dict[str, MissionHarness] = {}
_SNAPSHOT_CACHE_MAX = 128
# RBAC index (admin path only): (loaded_at, user-runnable mission ids).
_INDEX: tuple[float, frozenset[str]] | None = None
_INDEX_DEGRADED = False


def fallback_harness(mission_id: str | None, reason: str) -> MissionHarness:
    """The one runtime fallback; closed on built-ins for a known mission."""
    logger.warning(
        "Harness fallback for mission %s: %s — using the default harness",
        mission_id or "?",
        reason,
    )
    if not mission_id:
        return MissionHarness()
    return MissionHarness.model_validate(
        {"builtin_tools": {"deny": True, "deny_message_template": _CLOSED_DENY_TEMPLATE}}
    )


def reset_harness_cache_for_tests() -> None:
    global _INDEX, _INDEX_DEGRADED
    with _LOCK:
        _MISSION_CACHE.clear()
        _SNAPSHOT_CACHE.clear()
        _INDEX = None
        _INDEX_DEGRADED = False
    reset_lenient_warnings_for_tests()


# Kept for existing callers; one reset covers every cache now.
reset_mission_harness_cache_for_tests = reset_harness_cache_for_tests


def harness_index_degraded() -> bool:
    return _INDEX_DEGRADED


def _settings():
    from infra.config import settings

    return settings


def _ttl_seconds() -> float:
    return float(_settings().harness_index_ttl_seconds)


@contextmanager
def _db():
    """Sync session bounded by the harness statement timeout (Postgres)."""
    from sqlalchemy import text

    from infra.db import SessionLocal, engine

    db = SessionLocal()
    try:
        if engine.dialect.name == "postgresql":
            ms = int(_settings().harness_index_db_timeout_seconds * 1000)
            db.execute(text(f"SET LOCAL statement_timeout = '{ms}'"))
        yield db
    finally:
        db.close()


def _parse(mission_id: str, raw: Any, origin: str) -> MissionHarness:
    """Lenient parse; a bad/missing DB harness falls back to the seed file."""
    if isinstance(raw, dict):
        try:
            return parse_mission_harness_lenient(raw, source=f"{origin}:{mission_id}")
        except ValueError as exc:
            reason = f"invalid {origin} harness: {exc}"
    else:
        reason = f"no harness in {origin}"
    if origin == "db":
        seed = read_seed_harness_raw(mission_id)
        if seed is not None:
            return _parse(mission_id, seed[1], "seed")
    return fallback_harness(mission_id, reason)


def _read_source(mission_id: str) -> tuple[Any, Any, str]:
    """``(cache key, raw harness dict, origin)`` — one SELECT or one file read."""
    if _settings().harness_source != "seed":
        from sqlalchemy import select

        from infra import models

        with _db() as db:
            row = db.execute(
                select(models.Mission.execution_config, models.Mission.updated_at)
                .where(models.Mission.id == mission_id)
            ).first()
        if row is not None:
            execution_config, updated_at = row
            return (str(updated_at),), (execution_config or {}).get("harness"), "db"
    seed = read_seed_harness_raw(mission_id)
    if seed is None:
        return "missing", None, "seed"
    return seed[0], seed[1], "seed"


def load_mission_harness(mission_id: str) -> MissionHarness:
    if not mission_id:
        return fallback_harness(None, "no mission id")
    with _LOCK:
        entry = _MISSION_CACHE.get(mission_id)
    try:
        key, raw, origin = _read_source(mission_id)
    except Exception as exc:  # noqa: BLE001 — a source outage must not kill a run
        if entry is not None:
            logger.warning("Harness source failed for %s (%s): serving cached", mission_id, exc)
            return entry[2]
        seed = read_seed_harness_raw(mission_id)
        if seed is not None:
            return _parse(mission_id, seed[1], "seed")
        return fallback_harness(mission_id, f"harness source unavailable: {exc}")
    if entry is not None and entry[1] == key and time.monotonic() - entry[0] < _ttl_seconds():
        return entry[2]
    harness = _parse(mission_id, raw, origin)
    with _LOCK:
        _MISSION_CACHE[mission_id] = (time.monotonic(), key, harness)
    return harness


async def load_mission_harness_async(mission_id: str) -> MissionHarness:
    return await asyncio.to_thread(load_mission_harness, mission_id)


def _parse_snapshot(mission_id: str, raw: dict[str, Any]) -> MissionHarness:
    key = hashlib.sha256(
        json.dumps({"m": mission_id, "h": raw}, sort_keys=True, default=str).encode()
    ).hexdigest()
    cached = _SNAPSHOT_CACHE.get(key)
    if cached is not None:
        return cached
    parsed = parse_mission_harness_lenient(raw, source=f"mission {mission_id}")
    if len(_SNAPSHOT_CACHE) >= _SNAPSHOT_CACHE_MAX:
        _SNAPSHOT_CACHE.clear()
    _SNAPSHOT_CACHE[key] = parsed
    return parsed


def effective_harness(
    mission_id: str | None,
    execution_config: dict[str, Any] | None = None,
    *,
    harness: MissionHarness | None = None,
) -> MissionHarness:
    """The run's harness: *harness* if already resolved, else the execution's
    ``execution_config.harness`` snapshot, else the mission load."""
    if harness is not None:
        return harness
    if not mission_id:
        return fallback_harness(None, "no mission id")
    raw = (execution_config or {}).get("harness")
    if isinstance(raw, dict):
        try:
            return _parse_snapshot(mission_id, raw)
        except ValueError as exc:
            logger.warning(
                "Invalid execution_config.harness for mission %s (%s) — "
                "falling back to mission load",
                mission_id,
                exc,
            )
    return load_mission_harness(mission_id)


async def effective_harness_async(
    mission_id: str | None,
    execution_config: dict[str, Any] | None = None,
) -> MissionHarness:
    return await asyncio.to_thread(effective_harness, mission_id, execution_config)


def _runnable_ids_from_source() -> frozenset[str]:
    if _settings().harness_source == "seed":
        rows = []
        for path in iter_mission_seed_paths():
            try:
                mid, data = read_mission_seed_file(path)
            except Exception as exc:  # noqa: BLE001 — one bad file skips itself
                logger.warning("Skipping invalid seed mission file %s: %s", path, exc)
                continue
            rows.append((mid, data.get("harness"), "seed"))
    else:
        from sqlalchemy import select

        from infra import models

        with _db() as db:
            rows = [
                (str(mid), (ec or {}).get("harness"), "db")
                for mid, ec in db.execute(
                    select(models.Mission.id, models.Mission.execution_config)
                ).all()
            ]
    return frozenset(
        mid for mid, raw, origin in rows if _parse(mid, raw, origin).security.user_runnable
    )


def user_runnable_mission_ids() -> frozenset[str]:
    """Missions the JWT ``user`` role may run (cached for the TTL).

    On a refresh failure the last good grants stay, or NONE when there
    are none yet — grants never come back from seed files (fail closed).
    The failed attempt is cached too, so retries wait for the TTL.
    """
    global _INDEX, _INDEX_DEGRADED
    now = time.monotonic()
    cached = _INDEX
    if cached is not None and now - cached[0] < _ttl_seconds():
        return cached[1]
    try:
        ids, degraded = _runnable_ids_from_source(), False
    except Exception as exc:  # noqa: BLE001
        logger.error("Harness index refresh failed: %s", exc, exc_info=True)
        ids, degraded = (cached[1] if cached is not None else frozenset()), True
    with _LOCK:
        _INDEX = (now, ids)
        _INDEX_DEGRADED = degraded
    return ids


def resolve_no_version_system_prompt(agent_id: str | None) -> str:
    """Gọi từ: runtime/agent_node/node.py::deep_agent_node"""
    from runtime.deep_agent import DEFAULT_SYSTEM_PROMPT

    if not agent_id or not _AGENT_ID_RE.match(agent_id):
        return DEFAULT_SYSTEM_PROMPT
    from runtime.agents.registry import resolve_agent

    try:
        prompt = resolve_agent(agent_id, {"mission_id": ""}).fallback_system_prompt()
    except Exception:  # noqa: BLE001 — a broken agent class must not kill the run
        return DEFAULT_SYSTEM_PROMPT
    return prompt or DEFAULT_SYSTEM_PROMPT
