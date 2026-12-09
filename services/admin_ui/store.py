"""Read-only data access: Postgres/SQLite (SELECT only) + Redis (read only).

Design notes (kỳ 1, read-only monitor):

- The engine is created **lazily, on first use, never at import/boot**,
  so a down/missing DB cannot kill the service at startup. Every
  query is wrapped: a connection failure returns ``(None, reason)``
  and the endpoint answers HTTP 200 with ``unavailable`` set.
- Tables are declared here explicitly (SQLAlchemy Core, no ORM, no
  import of ``app.*``) with only the columns this service reads. The
  service never writes: no ``INSERT``/``UPDATE``/``DELETE`` anywhere,
  sessions are opened read-only (``engine.connect()`` + ``SELECT``).
  If a later migration renames a column, the query fails cleanly and
  the endpoint reports it as unavailable instead of crashing.
- Column list is pinned to the schema as of 2026-12-09
  (``app/models/mission.py``, ``mission_runtime.py``,
  ``execution.py``, ``schedule.py``).
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


def short_error(exc: Exception, max_chars: int = 300) -> str:
    """One-line, truncated ``ClassName: message`` for user-facing reasons.

    DB drivers (psycopg especially) emit multi-line, multi-host error
    dumps; the UI only needs the first line. Never includes the DB URL.
    """
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + " …"
    return text


METADATA = MetaData()

MISSIONS = Table(
    "missions",
    METADATA,
    Column("id", String(128), primary_key=True),
    Column("name", String(256)),
    Column("version", Integer),
    Column("objective", Text),
    Column("input_schema", JSON),
    Column("output_schema", JSON),
    Column("execution_config", JSON),
    Column("capabilities", JSON),
    Column("agent_id", String(128)),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
)

AGENTS = Table(
    "agents",
    METADATA,
    Column("id", String(128), primary_key=True),
    Column("name", String(256)),
    Column("provider", String(64)),
    Column("model", String(128)),
    Column("system_prompt", Text),
    Column("temperature", Float),
    Column("allowed_tools", JSON),
    Column("session_history", JSON),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
)

AGENT_VERSIONS = Table(
    "agent_versions",
    METADATA,
    Column("id", String(256), primary_key=True),
    Column("agent_id", String(128)),
    Column("version", Integer),
    Column("prompt_text", Text),
    Column("prompt_registry_version", Integer),
    Column("provider", String(64)),
    Column("model", String(128)),
    Column("temperature", Float),
    Column("allowed_tools", JSON),
    Column("tool_manifest", JSON),
    Column("manifest_sha256", String(64)),
    Column("git_sha", String(64)),
    Column("session_history", JSON),
    Column("source", String(64)),
    Column("is_active", Boolean),
    Column("created_at", DateTime),
)

MISSION_RUNTIMES = Table(
    "mission_runtimes",
    METADATA,
    Column("id", String(64), primary_key=True),
    Column("mission_id", String(128)),
    Column("session_id", String(128)),
    Column("generation", Integer),
    Column("thread_id", String(256)),
    Column("source", String(32)),
    Column("status", String(32)),
    Column("setup_todos", JSON),
    Column("work_state", JSON),
    Column("is_active", Boolean),
    Column("last_tick_at", DateTime),
    Column("last_refresh_at", DateTime),
    Column("rounds_completed", Integer),
    Column("deactivated_reason", Text),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
)

MISSION_RUNTIME_TODOS = Table(
    "mission_runtime_todos",
    METADATA,
    Column("id", Integer, primary_key=True),
    Column("runtime_id", String(64)),
    Column("content", Text),
    Column("content_hash", String(64)),
    Column("status", String(32)),
    Column("priority", Integer),
    Column("origin", String(32)),
    Column("reason", Text),
    Column("proposed_by", String(128)),
    Column("chat_id", String(128)),
    Column("card_message_id", String(128)),
    Column("decision_note", Text),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
)

EXECUTIONS = Table(
    "executions",
    METADATA,
    Column("id", String(128), primary_key=True),
    Column("mission_id", String(128)),
    Column("session_id", String(128)),
    Column("user_id", String(128)),
    Column("mission_version", Integer),
    Column("agent_id", String(128)),
    Column("agent_version", Integer),
    Column("agent_version_drift", Boolean),
    Column("mission_runtime_id", String(64)),
    Column("input", JSON),
    Column("status", String(32)),
    Column("error", Text),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
    Column("started_at", DateTime),
    Column("finished_at", DateTime),
)

SCHEDULES = Table(
    "schedules",
    METADATA,
    Column("id", String(128), primary_key=True),
    Column("mission_id", String(128)),
    Column("cron", String(64)),
    Column("input_data", JSON),
    Column("enabled", Boolean),
    Column("tenant", String(128)),
    Column("source", String(64)),
    Column("next_run_at", DateTime),
    Column("last_run_at", DateTime),
    Column("last_error", Text),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
)

_ENGINE_CACHE: dict[str, Engine] = {}


def get_engine(database_url: str) -> Engine:
    """Lazily create (and cache) one engine per URL. No connection yet."""
    engine = _ENGINE_CACHE.get(database_url)
    if engine is not None:
        return engine
    if database_url.startswith("sqlite"):
        engine = create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    else:
        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
        )
    _ENGINE_CACHE[database_url] = engine
    return engine


def reset_engine_cache() -> None:
    """Drop cached engines (tests only — lets env changes take effect)."""
    for engine in _ENGINE_CACHE.values():
        engine.dispose()
    _ENGINE_CACHE.clear()


def run_select(
    database_url: str, stmt: Any
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Run one read-only SELECT. Returns ``(rows, None)`` or ``(None, reason)``.

    ``database_url`` is never echoed back (it may hold a password).
    """
    if not database_url:
        return None, "DATABASE_URL chưa được cấu hình"
    try:
        engine = get_engine(database_url)
        with engine.connect() as conn:
            result = conn.execute(stmt)
            return [dict(row._mapping) for row in result], None
    except Exception as exc:  # noqa: BLE001 — any DB failure is "unavailable"
        logger.warning("admin-ui DB read failed: %s: %s", type(exc).__name__, exc)
        return None, f"không đọc được database ({short_error(exc)})"


def db_ping(database_url: str) -> tuple[bool, str]:
    """``(reachable, detail)`` — ``SELECT 1`` probe, never raises."""
    if not database_url:
        return False, "DATABASE_URL chưa được cấu hình"
    rows, error = run_select(database_url, select(1))
    if error is not None:
        return False, error
    return True, f"SELECT 1 ok ({len(rows or [])} row)"


def select_all(table: Table, order_by: Any = None, limit: int | None = None) -> Any:
    """``SELECT *`` helper for one table (read-only)."""
    stmt = select(table)
    if order_by is not None:
        stmt = stmt.order_by(order_by)
    if limit is not None:
        stmt = stmt.limit(limit)
    return stmt


# --- Redis (read-only: GET / SCAN only, never DEL/SET) ----------------------

_REDIS_CLIENT: Any = None
_REDIS_URL: str | None = None


def get_redis_client(redis_url: str) -> Any:
    """Lazily create one Redis client per URL. No connection yet."""
    global _REDIS_CLIENT, _REDIS_URL
    if _REDIS_CLIENT is not None and _REDIS_URL == redis_url:
        return _REDIS_CLIENT
    import redis

    _REDIS_CLIENT = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    _REDIS_URL = redis_url
    return _REDIS_CLIENT


def reset_redis_client() -> None:
    """Drop the cached Redis client (tests only)."""
    global _REDIS_CLIENT, _REDIS_URL
    _REDIS_CLIENT = None
    _REDIS_URL = None


def redis_ping(redis_url: str) -> tuple[bool, str]:
    """``(reachable, detail)`` — PING probe, never raises."""
    if not redis_url:
        return False, "CELERY_BROKER_URL/REDIS_URL chưa được cấu hình"
    try:
        client = get_redis_client(redis_url)
        client.ping()
        return True, "PING ok"
    except Exception as exc:  # noqa: BLE001 — any Redis failure is "unavailable"
        logger.warning("admin-ui Redis ping failed: %s: %s", type(exc).__name__, exc)
        return False, f"không tới được Redis ({short_error(exc)})"


def redis_scan_values(
    redis_url: str, pattern: str, limit: int = 200
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """SCAN keys matching ``pattern`` and GET each value (read-only).

    Returns ``(items, None)`` where each item is ``{"key", "value"}``
    (``value`` is the raw string, or ``None`` when the key vanished
    mid-scan), or ``(None, reason)`` when Redis is unreachable.
    """
    if not redis_url:
        return None, "CELERY_BROKER_URL/REDIS_URL chưa được cấu hình"
    try:
        client = get_redis_client(redis_url)
        items: list[dict[str, Any]] = []
        for key in client.scan_iter(match=pattern, count=100):
            if len(items) >= limit:
                break
            items.append({"key": key, "value": client.get(key)})
        return items, None
    except Exception as exc:  # noqa: BLE001 — any Redis failure is "unavailable"
        logger.warning(
            "admin-ui Redis scan failed (%s): %s: %s",
            pattern,
            type(exc).__name__,
            exc,
        )
        return None, f"không đọc được Redis ({short_error(exc)})"


def redis_scan_lists(
    redis_url: str, pattern: str, limit_keys: int = 200, limit_items: int = 100
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """SCAN keys matching ``pattern`` and LRANGE each (read-only).

    For ``router:pending:*`` keys, whose values are Redis lists of
    JSON turn records. Returns ``(items, None)`` where each item is
    ``{"key", "values": [raw strings]}``, or ``(None, reason)`` when
    Redis is unreachable.
    """
    if not redis_url:
        return None, "CELERY_BROKER_URL/REDIS_URL chưa được cấu hình"
    try:
        client = get_redis_client(redis_url)
        items: list[dict[str, Any]] = []
        for key in client.scan_iter(match=pattern, count=100):
            if len(items) >= limit_keys:
                break
            raw_values = client.lrange(key, 0, limit_items - 1)
            items.append({"key": key, "values": list(raw_values)})
        return items, None
    except Exception as exc:  # noqa: BLE001 — any Redis failure is "unavailable"
        logger.warning(
            "admin-ui Redis list scan failed (%s): %s: %s",
            pattern,
            type(exc).__name__,
            exc,
        )
        return None, f"không đọc được Redis ({short_error(exc)})"
