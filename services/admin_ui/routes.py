"""Read-only API for the admin UI (kỳ 1: monitor only)."""

from __future__ import annotations

import json
import os
from datetime import datetime, time, timezone
from typing import Any

from fastapi import APIRouter, Query

from services.admin_ui import store
from services.admin_ui.config import get_settings
from services.admin_ui.envelope import envelope, join_reasons
from services.admin_ui.limits import build_limits, cost_view_caps
from services.admin_ui.sources import (
    grep_log_lines,
    is_secret_name,
    load_yaml_dir,
    parse_mcp_capabilities,
    parse_router_metrics,
    platform_get,
    read_env_file,
    tail_log_lines,
)

router = APIRouter(prefix="/api", tags=["admin-ui"])

_DB_SOURCE = "bảng {table} (Postgres DATABASE_URL)"
_YAML_MISSIONS_SOURCE = "seeds/missions/*.yaml"



def _db_rows(stmt: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Run a SELECT against the configured DB (never raises)."""
    settings = get_settings()
    return store.run_select(settings.database_url, stmt)


def _mission_yamls() -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Mission YAMLs keyed by mission_id (+ load errors, if any)."""
    settings = get_settings()
    items, errors = load_yaml_dir(settings.missions_dir)
    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        mission_id = str(item["data"].get("mission_id") or item["file"])
        by_id[mission_id] = item
    return by_id, errors


def _agent_yamls() -> tuple[list[dict[str, Any]], list[str]]:
    settings = get_settings()
    return load_yaml_dir(settings.agents_dir)


def _log_lines() -> tuple[list[str] | None, str | None]:
    """Tail of the configured API log (None + reason when unavailable)."""
    settings = get_settings()
    if not settings.log_path:
        return None, "chưa cấu hình ADMIN_UI_LOG_PATH — không có file log để đọc"
    lines = tail_log_lines(settings.log_path)
    if lines is None:
        return None, f"không đọc được file log {settings.log_path}"
    return lines, None


def _clamp_limit(limit: int, default: int = 20, maximum: int = 100) -> int:
    return max(1, min(limit, maximum)) if limit else default


def _coerce(raw: str | None) -> Any:
    """Best-effort int/float coercion for env values (else the raw string)."""
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw



@router.get("/health")
def health() -> dict[str, Any]:
    """Service status + whether DB / Redis / platform API are reachable."""
    settings = get_settings()
    db_ok, db_detail = store.db_ping(settings.database_url)
    redis_ok, redis_detail = store.redis_ping(settings.redis_url)
    status, payload, api_error = platform_get(settings, "/health")
    api_ok = status is not None and status < 400
    checks = {
        "database": {"reachable": db_ok, "detail": db_detail},
        "redis": {"reachable": redis_ok, "detail": redis_detail},
        "platform_api": {
            "reachable": api_ok,
            "detail": (
                f"GET {settings.api_base_url}/health -> HTTP {status}"
                + (f" status={payload.get('status')}" if isinstance(payload, dict) else "")
                if api_ok
                else (api_error or "không tới được API")
            ),
        },
    }
    overall = "ok" if (db_ok and redis_ok and api_ok) else "degraded"
    return envelope(
        {
            "service": "admin-ui",
            "status": overall,
            "checks": checks,
        },
        source="admin-ui self-check + GET {api}/health".format(
            api=settings.api_base_url
        ),
        unavailable=join_reasons(
            [
                "" if db_ok else f"database: {db_detail}",
                "" if redis_ok else f"redis: {redis_detail}",
                "" if api_ok else f"platform API: {api_error}",
            ]
        ),
    )


@router.get("/overview")
def overview() -> dict[str, Any]:
    """Dashboard numbers: missions, active runtimes, F11 queue, today's"""
    settings = get_settings()
    reasons: list[str] = []

    missions_rows, missions_error = _db_rows(store.select_all(store.MISSIONS))
    if missions_rows is not None:
        missions_loaded = len(missions_rows)
    else:
        reasons.append(f"missions: {missions_error}")
        yamls, yaml_errors = _mission_yamls()
        reasons.extend(yaml_errors)
        missions_loaded = len(yamls) if yamls else None
        if yamls:
            reasons.append("missions: chỉ đếm được từ YAML (DB vắng)")

    runtimes_rows, runtimes_error = _db_rows(store.select_all(store.MISSION_RUNTIMES))
    if runtimes_rows is not None:
        runtimes_active = sum(1 for r in runtimes_rows if r.get("status") == "active")
    else:
        reasons.append(f"runtimes: {runtimes_error}")
        runtimes_active = None

    todos_rows, todos_error = _db_rows(store.select_all(store.MISSION_RUNTIME_TODOS))
    if todos_rows is not None:
        todos_pending_approval = sum(
            1 for t in todos_rows if t.get("status") == "pending_approval"
        )
    else:
        reasons.append(f"todos: {todos_error}")
        todos_pending_approval = None

    # Naive UTC, like every other datetime in this codebase (the platform
    # stores naive UTC in DateTime columns).
    today_start = datetime.combine(
        datetime.now(timezone.utc).date(), time(0, 0)
    )
    executions_rows, executions_error = _db_rows(
        store.select_all(store.EXECUTIONS).where(
            store.EXECUTIONS.c.created_at >= today_start
        )
    )
    if executions_rows is not None:
        by_status: dict[str, int] = {}
        for row in executions_rows:
            status = str(row.get("status") or "unknown")
            by_status[status] = by_status.get(status, 0) + 1
        executions_today = {
            "total": len(executions_rows),
            "by_status": by_status,
            "fast_answers": sum(
                1 for r in executions_rows if str(r.get("id") or "").startswith("fast-")
            ),
        }
    else:
        reasons.append(f"executions: {executions_error}")
        executions_today = None

    status, payload, api_error = platform_get(settings, "/health")
    harness_degraded = None
    if isinstance(payload, dict):
        harness_degraded = payload.get("harness_index_degraded")
    elif api_error:
        reasons.append(f"platform /health: {api_error}")
    lines, log_error = _log_lines()
    drift_lines = grep_log_lines(lines, "drift", limit=3) if lines is not None else []
    if log_error:
        reasons.append(f"drift log: {log_error}")

    # worker_budget decided? True only when some mission YAML pins
    # execution.worker_budget; the shipped YAML leaves it commented
    # (mặc định 10 calls / 0 tokens, chưa được tran quyết).
    yamls, yaml_errors = _mission_yamls()
    reasons.extend(yaml_errors)
    worker_budget_decided: bool | None = None
    if yamls:
        worker_budget_decided = any(
            isinstance((item["data"].get("execution") or {}).get("worker_budget"), dict)
            for item in yamls.values()
        )
    by_status_map = (
        executions_today["by_status"] if executions_today is not None else {}
    )
    drift = {
        "harness_index_degraded": harness_degraded,
        "log_lines": drift_lines,
        "note": (
            "drift chỉ log lúc API/worker khởi động (không có endpoint) — "
            "đây là các dòng log gần nhất chứa 'drift', không phải trạng thái live"
            if drift_lines
            else "không tìm thấy dòng drift nào trong log đã đọc"
        ),
    }

    return envelope(
        {
            "missions_loaded": missions_loaded,
            "runtimes_active": runtimes_active,
            "todos_pending_approval": todos_pending_approval,
            # Aliases the frontend reads (same values, second names):
            "pending_approval_todos": todos_pending_approval,
            "executions_today": executions_today,
            "executions_today_succeeded": by_status_map.get("SUCCEEDED"),
            "executions_today_failed": by_status_map.get("FAILED"),
            "executions_today_fast": (
                executions_today["fast_answers"] if executions_today else None
            ),
            "worker_budget_decided": worker_budget_decided,
            "warnings": reasons,
            "drift": drift,
        },
        source=(
            "bảng missions/mission_runtimes/mission_runtime_todos/executions"
            f" + GET {settings.api_base_url}/health + log"
        ),
        unavailable=join_reasons(reasons),
    )



@router.get("/missions")
def list_missions() -> dict[str, Any]:
    """Missions: DB rows first, YAML files fill in anything the DB lacks."""
    reasons: list[str] = []
    rows, error = _db_rows(store.select_all(store.MISSIONS))
    yamls, yaml_errors = _mission_yamls()
    reasons.extend(yaml_errors)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    if rows is not None:
        for row in rows:
            mission_id = str(row.get("id"))
            seen.add(mission_id)
            execution_config = row.get("execution_config") or {}
            items.append(
                {
                    "id": mission_id,
                    "name": row.get("name"),
                    "objective": row.get("objective"),
                    "agent_id": row.get("agent_id"),
                    "capabilities": row.get("capabilities") or [],
                    "version": row.get("version"),
                    "input_schema": row.get("input_schema") or {},
                    "output_schema": row.get("output_schema") or {},
                    "execution_config": execution_config,
                    "harness": execution_config.get("harness") or {},
                    "origin": "db",
                    "yaml_path": f"seeds/missions/{yamls[mission_id]['file']}"
                    if mission_id in yamls
                    else None,
                }
            )
    else:
        reasons.append(f"DB: {error}")
    for mission_id, item in yamls.items():
        if mission_id in seen:
            continue
        data = item["data"]
        items.append(
            {
                "id": mission_id,
                "name": data.get("name"),
                "objective": data.get("objective"),
                "agent_id": (data.get("execution") or {}).get("agent_id"),
                "capabilities": data.get("capabilities") or [],
                "version": data.get("version"),
                "input_schema": data.get("input_schema") or {},
                "output_schema": data.get("output_schema") or {},
                "execution_config": data.get("execution") or {},
                "harness": data.get("harness") or {},
                "origin": "yaml",
                "yaml_path": f"seeds/missions/{item['file']}",
            }
        )
    items.sort(key=lambda item: str(item["id"]))
    return envelope(
        items,
        source="bảng missions + seeds/missions/*.yaml",
        unavailable=join_reasons(reasons),
    )


@router.get("/agents")
def list_agents() -> dict[str, Any]:
    """Agents + their versions. DB first; YAML seeds when the DB is down."""
    reasons: list[str] = []
    rows, error = _db_rows(store.select_all(store.AGENTS))
    versions_rows, versions_error = _db_rows(
        store.select_all(store.AGENT_VERSIONS)
    )
    if versions_error is not None:
        reasons.append(f"agent_versions: {versions_error}")
    versions_by_agent: dict[str, list[dict[str, Any]]] = {}
    if versions_rows is not None:
        for version in versions_rows:
            versions_by_agent.setdefault(str(version.get("agent_id")), []).append(
                {
                    "version": version.get("version"),
                    "provider": version.get("provider"),
                    "model": version.get("model"),
                    "temperature": version.get("temperature"),
                    "is_active": version.get("is_active"),
                    "manifest_sha256": version.get("manifest_sha256"),
                    "git_sha": version.get("git_sha"),
                    "source": version.get("source"),
                    "session_history": version.get("session_history"),
                }
            )
    items: list[dict[str, Any]] = []
    if rows is not None:
        for row in rows:
            agent_id = str(row.get("id"))
            provider = row.get("provider")
            items.append(
                {
                    "id": agent_id,
                    "name": row.get("name"),
                    "provider": provider,
                    "model": row.get("model"),
                    "temperature": row.get("temperature"),
                    "allowed_tools": row.get("allowed_tools") or [],
                    "session_history": row.get("session_history"),
                    "provider_note": (
                        "nhãn legacy = provider global, không phải provider thật"
                        if provider == "openai"
                        else None
                    ),
                    "versions": sorted(
                        versions_by_agent.get(agent_id, []),
                        key=lambda v: v.get("version") or 0,
                    ),
                    "origin": "db",
                }
            )
    else:
        reasons.append(f"DB: {error}")
        yaml_items, yaml_errors = _agent_yamls()
        reasons.extend(yaml_errors)
        for item in yaml_items:
            data = item["data"]
            agent_id = str(data.get("agent_id") or data.get("id") or item["file"])
            provider = data.get("provider")
            items.append(
                {
                    "id": agent_id,
                    "name": data.get("name"),
                    "provider": provider,
                    "model": data.get("model"),
                    "temperature": data.get("temperature"),
                    "allowed_tools": data.get("allowed_tools") or [],
                    "session_history": data.get("session_history"),
                    "provider_note": (
                        "nhãn legacy = provider global, không phải provider thật"
                        if provider == "openai"
                        else None
                    ),
                    "versions": [],
                    "origin": "yaml",
                }
            )
    items.sort(key=lambda item: str(item["id"]))
    return envelope(
        items,
        source="bảng agents + agent_versions (+ seeds/agents/*.yaml khi DB vắng)",
        unavailable=join_reasons(reasons),
    )



@router.get("/runtimes")
def list_runtimes(
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """All mission runtimes (DB read-only), newest first, with per-runtime"""
    rows, error = _db_rows(
        store.select_all(
            store.MISSION_RUNTIMES,
            order_by=store.MISSION_RUNTIMES.c.updated_at.desc(),
            limit=_clamp_limit(limit, default=50, maximum=200),
        )
    )
    if rows is None:
        return envelope(
            [],
            source=_DB_SOURCE.format(table="mission_runtimes"),
            unavailable=error,
        )
    todos_rows, todos_error = _db_rows(store.select_all(store.MISSION_RUNTIME_TODOS))
    counts: dict[str, dict[str, int]] = {}
    if todos_rows is not None:
        for todo in todos_rows:
            bucket = counts.setdefault(str(todo.get("runtime_id")), {
                "open": 0, "pending_approval": 0, "completed": 0, "total": 0,
            })
            bucket["total"] += 1
            status = str(todo.get("status") or "")
            if status in ("pending", "in_progress"):
                bucket["open"] += 1
            elif status == "pending_approval":
                bucket["pending_approval"] += 1
            elif status == "completed":
                bucket["completed"] += 1
    reasons = [f"todos: {todos_error}"] if todos_error else []
    items = [
        {**row, "todo_counts": counts.get(str(row.get("id")), {
            "open": 0, "pending_approval": 0, "completed": 0, "total": 0,
        })}
        for row in rows
    ]
    return envelope(
        items,
        source="bảng mission_runtimes + mission_runtime_todos",
        unavailable=join_reasons(reasons),
    )


@router.get("/runtimes/{runtime_id}/todos")
def list_runtime_todos(runtime_id: str) -> dict[str, Any]:
    """Todo list of one runtime (DB read-only, view-only in kỳ 1)."""
    runtime_rows, runtime_error = _db_rows(
        store.select_all(store.MISSION_RUNTIMES).where(
            store.MISSION_RUNTIMES.c.id == runtime_id
        )
    )
    if runtime_rows is None:
        return envelope(
            [],
            source=_DB_SOURCE.format(table="mission_runtime_todos"),
            unavailable=runtime_error,
        )
    if not runtime_rows:
        return envelope(
            [],
            source=_DB_SOURCE.format(table="mission_runtime_todos"),
            unavailable=f"runtime {runtime_id} không có trong bảng mission_runtimes",
        )
    rows, error = _db_rows(
        store.select_all(store.MISSION_RUNTIME_TODOS)
        .where(store.MISSION_RUNTIME_TODOS.c.runtime_id == runtime_id)
        .order_by(
            store.MISSION_RUNTIME_TODOS.c.priority,
            store.MISSION_RUNTIME_TODOS.c.created_at,
        )
    )
    if rows is None:
        return envelope(
            [],
            source=_DB_SOURCE.format(table="mission_runtime_todos"),
            unavailable=error,
        )
    runtime = runtime_rows[0]
    return envelope(
        {
            "runtime": {
                "id": runtime.get("id"),
                "mission_id": runtime.get("mission_id"),
                "session_id": runtime.get("session_id"),
                "status": runtime.get("status"),
                "is_active": runtime.get("is_active"),
                "generation": runtime.get("generation"),
            },
            "todos": rows,
        },
        source="bảng mission_runtime_todos",
        unavailable=None,
    )



@router.get("/executions")
def list_executions(
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Executions — platform API first (``GET /executions``), DB fallback."""
    settings = get_settings()
    clamped = _clamp_limit(limit, default=20, maximum=100)
    status, payload, api_error = platform_get(
        settings, "/executions", params={"limit": clamped}
    )
    if api_error is None and isinstance(payload, list):
        return envelope(
            {"items": payload, "via": "platform_api"},
            source=f"GET {settings.api_base_url}/executions?limit={clamped}",
            unavailable=None,
        )
    rows, db_error = _db_rows(
        store.select_all(
            store.EXECUTIONS,
            order_by=store.EXECUTIONS.c.created_at.desc(),
            limit=clamped,
        )
    )
    if rows is None:
        return envelope(
            {"items": [], "via": None},
            source="GET {api}/executions, fallback bảng executions".format(
                api=settings.api_base_url
            ),
            unavailable=join_reasons(
                [f"platform API: {api_error}", f"DB: {db_error}"]
            ),
        )
    return envelope(
        {"items": rows, "via": "db"},
        source="bảng executions (platform API vắng: {})".format(api_error),
        unavailable=f"platform API vắng ({api_error}) — đọc trực tiếp từ DB",
    )



@router.get("/limits")
def list_limits() -> dict[str, Any]:
    """Merged harness-limits lookup (YAML + .env + code constants)."""
    settings = get_settings()
    rows, notes = build_limits(settings)
    return envelope(
        rows,
        source=(
            "seeds/missions/*.yaml + runtime/harness/defaults.yaml + "
            ".env/.env.example + runtime/context_budget.py + "
            "runtime/tool_call_enforcement.py"
        ),
        unavailable=join_reasons(notes),
    )


@router.get("/cost")
def cost_view() -> dict[str, Any]:
    """Daily LLM cost (Redis counters) + DM usage vs caps — read-only."""
    settings = get_settings()
    reasons: list[str] = []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    caps = cost_view_caps(settings)

    def _usd(cents: int | None) -> float | None:
        return round(cents / 100, 2) if cents is not None else None

    def _pct(spent: float | None, cap: Any) -> float | None:
        if spent is None or not isinstance(cap, (int, float)) or not cap:
            return None
        return round(spent / float(cap) * 100, 1)

    # Cost counters are integer USD cents (INCRBY per execution, group 1).
    account: dict[str, Any] | None = None
    missions: list[dict[str, Any]] = []
    cost_raw, cost_error = store.redis_scan_values(settings.redis_url, "llm:cost:*")
    if cost_raw is None:
        reasons.append(f"chi phí (Redis): {cost_error}")
    else:
        skipped = 0
        for entry in cost_raw:
            key = str(entry.get("key") or "")
            try:
                cents = int(str(entry.get("value")))
            except (TypeError, ValueError):
                skipped += 1
                continue
            if key.startswith("llm:cost:account:"):
                if key.removeprefix("llm:cost:account:") == today:
                    spent = _usd(cents)
                    account = {
                        "spent_cents": cents,
                        "spent_usd": spent,
                        "cap_usd": caps.get("COST_CAP_ACCOUNT_DAY_USD"),
                        "pct": _pct(spent, caps.get("COST_CAP_ACCOUNT_DAY_USD")),
                    }
            elif key.startswith("llm:cost:mission:"):
                rest = key.removeprefix("llm:cost:mission:")
                mission_id, _, date = rest.rpartition(":")
                if date == today and mission_id:
                    spent = _usd(cents)
                    missions.append(
                        {
                            "mission_id": mission_id,
                            "spent_cents": cents,
                            "spent_usd": spent,
                            "cap_usd": caps.get("COST_CAP_MISSION_DAY_USD"),
                            "pct": _pct(spent, caps.get("COST_CAP_MISSION_DAY_USD")),
                        }
                    )
                else:
                    skipped += 1
            else:
                skipped += 1
        if skipped:
            reasons.append(f"chi phí (Redis): bỏ qua {skipped} key không parse được")
        missions.sort(key=lambda m: m["spent_cents"], reverse=True)

    # DM cap counters are integer counts (INCR per scheduled/active DM).
    dm: list[dict[str, Any]] = []
    dm_raw, dm_error = store.redis_scan_values(settings.redis_url, "lark:dm_cap:*")
    if dm_raw is None:
        reasons.append(f"DM cap (Redis): {dm_error}")
    else:
        skipped = 0
        for entry in dm_raw:
            key = str(entry.get("key") or "")
            try:
                sent = int(str(entry.get("value")))
            except (TypeError, ValueError):
                skipped += 1
                continue
            rest = key.removeprefix("lark:dm_cap:")
            user_id, _, date = rest.rpartition(":")
            if date == today and user_id:
                dm.append(
                    {
                        "user_id": user_id,
                        "sent_today": sent,
                        "cap": caps.get("MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY"),
                    }
                )
            else:
                skipped += 1
        if skipped:
            reasons.append(f"DM cap (Redis): bỏ qua {skipped} key không parse được")
        dm.sort(key=lambda d: d["sent_today"], reverse=True)

    return envelope(
        {
            "date": today,
            "caps": {
                "execution_usd": caps.get("COST_CAP_EXECUTION_USD"),
                "mission_day_usd": caps.get("COST_CAP_MISSION_DAY_USD"),
                "account_day_usd": caps.get("COST_CAP_ACCOUNT_DAY_USD"),
                "dm_per_user_per_day": caps.get("MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY"),
            },
            "account": account,
            "missions": missions,
            "dm": dm,
        },
        source=(
            "Redis (llm:cost:* / lark:dm_cap:*) + .env/.env.example "
            "(caps, fallback default của code)"
        ),
        unavailable=join_reasons(reasons),
    )


_ROUTER_RULES: list[dict[str, str]] = [
    {
        "order": "1",
        "rule": "mode",
        "description": "mode trong catalog.mode_map thì resolve thẳng mission đó",
        "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules",
    },
    {
        "order": "2",
        "rule": "flush",
        "description": "turn đang flush (đã hold trước đó) dùng lại quyết định lúc hold",
        "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules",
    },
    {
        "order": "3",
        "rule": "card",
        "description": "card_action mang mission_id thì resolve mission đó",
        "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules",
    },
    {
        "order": "4",
        "rule": "binding",
        "description": (
            "binding Redis router:mission-binding:{session_id} (TTL 7 ngày); "
            "binding mission khác thì clarify và nêu tên mission đó (F5c)"
        ),
        "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules",
    },
    {
        "order": "5",
        "rule": "single_mission",
        "description": (
            "catalog đúng 1 mission = mission đã load thì resolve thẳng "
            "(tran 2026-12-09, sửa cold-start)"
        ),
        "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules",
    },
    {
        "order": "6",
        "rule": "clarify",
        "description": (
            "không rule nào trúng thì clarify, không đoán; fallback 2 tầng D1: "
            "mission đã xác định thì theo fallback_decision (mặc định execute), "
            "chưa xác định thì clarify"
        ),
        "source": (
            "runtime/router/resolve_mission.py:mission_clarify_reply + "
            "runtime/router/understand.py:_fallback_or_clarify"
        ),
    },
]


@router.get("/router")
def router_state() -> dict[str, Any]:
    """Router: rule order (code), per-mission router config (YAML),"""
    settings = get_settings()
    reasons: list[str] = []

    yamls, yaml_errors = _mission_yamls()
    reasons.extend(yaml_errors)
    router_configs = []
    for mission_id, item in yamls.items():
        harness = item["data"].get("harness") or {}
        router_configs.append(
            {
                "mission_id": mission_id,
                "config": harness.get("router") or {},
                "yaml_path": f"seeds/missions/{item['file']}",
            }
        )
    router_model = os.environ.get("ROUTER_LLM_MODEL") or None

    bindings: list[dict[str, Any]] | None = None
    bindings_raw, bindings_error = store.redis_scan_values(
        settings.redis_url, "router:mission-binding:*"
    )
    if bindings_raw is not None:
        bindings = []
        for entry in bindings_raw:
            parsed: dict[str, Any] = {}
            try:
                parsed = json.loads(entry["value"] or "")
            except (TypeError, ValueError):
                parsed = {}
            bindings.append(
                {
                    "key": entry["key"],
                    "session_id": entry["key"].removeprefix(
                        "router:mission-binding:"
                    ),
                    "mission_id": parsed.get("mission_id"),
                    "source": parsed.get("source"),
                    "at": parsed.get("at"),
                }
            )
    else:
        reasons.append(f"bindings (Redis): {bindings_error}")

    pending: list[dict[str, Any]] | None = None
    pending_raw, pending_error = store.redis_scan_lists(
        settings.redis_url, "router:pending:*"
    )
    if pending_raw is not None:
        pending = []
        for entry in pending_raw:
            key = entry["key"]
            rest = key.removeprefix("router:pending:")
            mission_id, _, session_id = rest.partition(":")
            turns: list[dict[str, Any]] = []
            for raw in entry["values"]:
                try:
                    turn = json.loads(raw)
                    turns.append(turn if isinstance(turn, dict) else {"raw": raw})
                except (TypeError, ValueError):
                    turns.append({"raw": raw})
            pending.append(
                {
                    "key": key,
                    "mission_id": mission_id,
                    "session_id": session_id,
                    "turn_count": len(turns),
                    "turns": turns,
                }
            )
    else:
        reasons.append(f"pending turns (Redis): {pending_error}")

    lines, log_error = _log_lines()
    if lines is not None:
        metrics = parse_router_metrics(lines)
        metrics_note = (
            "tổng hợp từ log (dòng 'router.metrics') — KHÔNG phải số live: "
            "counter E3 chỉ nằm trong bộ nhớ tiến trình API, reset khi restart"
        )
        recent_logs = grep_log_lines(lines, "router", limit=5)
    else:
        reasons.append(f"router metrics (log): {log_error}")
        metrics = None
        metrics_note = "không có file log để tổng hợp metrics"
        recent_logs = []

    return envelope(
        {
            "rules": _ROUTER_RULES,
            "router_configs": router_configs,
            "router_model": router_model,
            "router_model_note": (
                "ROUTER_LLM_MODEL rỗng → dùng model của agent version "
                "(xem runtime/router/model.py)"
                if router_model is None
                else None
            ),
            "bindings": bindings,
            "pending_turns": pending,
            "metrics": metrics,
            "metrics_note": metrics_note,
            # Aliases the frontend reads (same values, second names):
            "decisions": metrics["decisions"] if metrics else {},
            "p95_latency_ms": metrics["p95_latency_ms"] if metrics else None,
            "fallback_rate": metrics["fallback_rate"] if metrics else None,
            "execute_pct": (
                (metrics["decision_rate"].get("execute") or 0.0) * 100
                if metrics
                else None
            ),
            "config": router_configs,
            "recent_logs": recent_logs,
        },
        source=(
            "runtime/router/resolve_mission.py + seeds/missions/*.yaml + "
            "Redis (router:mission-binding:* / router:pending:*) + log (router.metrics)"
        ),
        unavailable=join_reasons(reasons),
    )


@router.get("/schedules")
def list_schedules() -> dict[str, Any]:
    """Schedules — platform API first (``GET /schedules``), DB fallback —"""
    settings = get_settings()
    reasons: list[str] = []
    status, payload, api_error = platform_get(settings, "/schedules")
    schedules: list[dict[str, Any]] | None = None
    via = None
    if api_error is None and isinstance(payload, list):
        schedules = payload
        via = "platform_api"
    else:
        rows, db_error = _db_rows(store.select_all(store.SCHEDULES))
        if rows is not None:
            schedules = rows
            via = "db"
            reasons.append(f"platform API vắng ({api_error}) — đọc trực tiếp từ DB")
        else:
            reasons.append(f"platform API: {api_error}")
            reasons.append(f"DB: {db_error}")
            schedules = []
    yamls, yaml_errors = _mission_yamls()
    reasons.extend(yaml_errors)
    loops: list[dict[str, Any]] = []
    for mission_id, item in yamls.items():
        harness = item["data"].get("harness") or {}
        for loop in harness.get("loops") or []:
            if not isinstance(loop, dict):
                continue
            loops.append(
                {
                    "mission_id": mission_id,
                    "id": loop.get("id"),
                    "cron": loop.get("cron"),
                    "enabled": loop.get("enabled"),
                    "description": loop.get("description"),
                    "input": loop.get("input"),
                    "yaml_path": f"seeds/missions/{item['file']}",
                    "note": (
                        "xóa loop khỏi YAML KHÔNG xóa Schedule row — "
                        "disable/delete qua API schedules"
                    ),
                }
            )
    return envelope(
        {"schedules": schedules, "loops": loops, "via": via},
        source="GET {api}/schedules (fallback bảng schedules) + seeds/missions/*.yaml".format(
            api=settings.api_base_url
        ),
        unavailable=join_reasons(reasons),
    )


@router.get("/tools")
def list_tools() -> dict[str, Any]:
    """Tool registry (platform API) + MCP server/capability maps (.env)"""
    settings = get_settings()
    reasons: list[str] = []

    _, registry, registry_error = platform_get(settings, "/tools")
    if registry_error is not None:
        reasons.append(f"GET /tools: {registry_error}")
        registry = None
    _, db_tools, db_tools_error = platform_get(settings, "/tools/db")
    if db_tools_error is not None:
        reasons.append(f"GET /tools/db: {db_tools_error}")
        db_tools = None

    live_env = read_env_file(settings.env_path)
    live_env.update(read_env_file(settings.admin_ui_env_path))
    live_env.update(
        {k: v for k, v in os.environ.items() if k.startswith(("LARK_", "RAG_"))}
    )
    mcp: dict[str, Any] = {}
    for prefix in ("LARK", "RAG"):
        server_url = live_env.get(f"{prefix}_MCP_SERVER_URL")
        transport = live_env.get(f"{prefix}_MCP_TRANSPORT")
        capabilities = parse_mcp_capabilities(
            live_env.get(f"{prefix}_MCP_TOOL_CAPABILITIES")
        )
        mcp[prefix.lower()] = {
            "server_url": server_url,
            "transport": transport,
            "capabilities": capabilities,
            "capabilities_note": (
                None
                if capabilities is not None
                else "chưa cấu hình hoặc parse lỗi — xem .env"
            ),
        }

    lines, log_error = _log_lines()
    if lines is not None:
        drift_lines = grep_log_lines(lines, "drift", limit=5)
    else:
        reasons.append(f"drift log: {log_error}")
        drift_lines = []
    drift = {
        "log_lines": drift_lines,
        "note": (
            "drift chỉ log 1 lần lúc API/worker khởi động "
            "(run_startup_config_check) — đây là các dòng log gần nhất, "
            "không phải trạng thái live; "
            "RAG pool stats chỉ nằm trong bộ nhớ worker, không có số live"
        ),
    }

    return envelope(
        {
            "registry": registry,
            "db_tools": db_tools,
            # Alias the frontend reads for the tool list.
            "tools": registry,
            "mcp": mcp,
            "drift": drift,
        },
        source=(
            "GET {api}/tools + GET {api}/tools/db + .env "
            "(LARK_MCP_* / RAG_MCP_*) + log (drift)"
        ).format(api=settings.api_base_url),
        unavailable=join_reasons(reasons),
    )


@router.get("/settings")
def list_settings() -> dict[str, Any]:
    """Env vars: name + set/unset + where defined. Secret values are"""
    settings = get_settings()
    reasons: list[str] = []
    example = read_env_file(settings.env_example_path)
    if not settings.env_example_path.is_file():
        reasons.append("không tìm thấy .env.example")
    admin_example = read_env_file(settings.admin_ui_env_example_path)
    if not settings.admin_ui_env_example_path.is_file():
        reasons.append("không tìm thấy .env.admin-ui.example")
    template = {**example, **admin_example}

    env_files = [
        (".env", settings.env_path),
        (".env.admin-ui", settings.admin_ui_env_path),
        (".env.api", settings.root / ".env.api"),
        (".env.worker", settings.root / ".env.worker"),
        (".env.worker-lark", settings.root / ".env.worker-lark"),
        (".env.beat", settings.root / ".env.beat"),
        (".env.seed", settings.root / ".env.seed"),
        (".env.mcp-tools", settings.root / ".env.mcp-tools"),
        (".env.user-service", settings.root / ".env.user-service"),
        (".env.lark-frame", settings.root / ".env.lark-frame"),
    ]
    file_values: dict[str, dict[str, str]] = {}
    for label, path in env_files:
        values = read_env_file(path)
        if values:
            file_values[label] = values

    items: list[dict[str, Any]] = []
    for name in sorted(template):
        secret = is_secret_name(name)
        defined_in = [
            label
            for label, values in file_values.items()
            if name in values
        ]
        live_value: str | None = None
        is_set = False
        for values in file_values.values():
            if name in values and values[name] != "":
                is_set = True
                live_value = values[name]
                break
        if name in os.environ and os.environ[name] != "":
            is_set = True
            if not defined_in:
                defined_in = ["environment"]
            if live_value is None:
                live_value = os.environ[name]
        # Non-secrets show the effective value: live when set, else the
        # .env.example default (the code default matches it). defined_in
        # stays empty in the default case, so the UI can tell them apart.
        display_value: Any = live_value
        if not secret and display_value is None:
            display_value = template.get(name)
        items.append(
            {
                "name": name,
                "is_secret": secret,
                # Aliases the frontend reads (same values, second names).
                "secret": secret,
                "is_set": is_set,
                "set": is_set,
                "value": None if secret else _coerce(display_value),
                "example_value": None if secret else _coerce(template.get(name)),
                "defined_in": defined_in,
            }
        )
    return envelope(
        {
            "variables": items,
            "env_split_note": (
                "thứ tự ưu tiên: shell env > .env.<service> > .env "
                "(xem scripts/run-service.sh); secret chỉ hiện tên + đã set/chưa set"
            ),
        },
        source=(
            ".env.example + .env.admin-ui.example + .env + .env.<service> "
            "(chỉ tên, không giá trị secret)"
        ),
        unavailable=join_reasons(reasons),
    )
