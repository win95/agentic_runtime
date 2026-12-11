"""Harness-limits lookup — one merged table from the three real sources."""

from __future__ import annotations

import os
from fractions import Fraction
from typing import Any

from services.admin_ui.config import AdminUISettings
from services.admin_ui.sources import load_yaml_dir, load_yaml_file, read_env_file

# Env vars shown in the limits table (name -> default from .env.example
# is read live; the second element is the change/effective note).
_ENV_LIMIT_VARS: tuple[tuple[str, str, str], ...] = (
    ("MISSION_RUNTIME_TODO_MAX", ".env", "restart service API/worker/beat"),
    ("MISSION_RUNTIME_ACTIVE_MAX_CYCLES", ".env", "restart service API/worker/beat"),
    (
        "MISSION_RUNTIME_SESSION_MAX_AGE_DAYS",
        ".env",
        "restart service API/worker/beat",
    ),
    (
        "MISSION_RUNTIME_ACTIVE_TICK_MINUTES",
        ".env",
        "restart service beat (chu kỳ tick)",
    ),
    (
        "MISSION_RUNTIME_ACTIVE_CYCLE_REST_MINUTES",
        ".env",
        "restart service beat/worker",
    ),
    (
        "MISSION_RUNTIME_ACTIVE_MAX_TODOS_PER_CYCLE",
        ".env",
        "restart service beat/worker",
    ),
    (
        "MISSION_RUNTIME_WORK_STATE_MAX_CHARS",
        ".env",
        "restart service API/worker",
    ),
    (
        "MISSION_RUNTIME_WORKER_MAX_TOOL_CALLS",
        ".env",
        "restart service worker",
    ),
    (
        "MISSION_RUNTIME_WORKER_MAX_RESULT_TOKENS",
        ".env",
        "restart service worker",
    ),
    (
        "MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT",
        ".env",
        "restart service worker/beat",
    ),
    (
        "MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY",
        ".env",
        "restart service worker",
    ),
    ("COST_CAP_EXECUTION_USD", ".env", "restart service API/worker"),
    ("COST_CAP_MISSION_DAY_USD", ".env", "restart service API/worker/beat"),
    ("COST_CAP_ACCOUNT_DAY_USD", ".env", "restart service API/worker/beat"),
    (
        "COST_CAP_DEGRADED_WORKER_BUDGET_RATIO",
        ".env",
        "restart service API/worker",
    ),
    (
        "FRESHNESS_WORK_STATE_MAX_AGE_DAYS",
        ".env",
        "restart service worker",
    ),
    ("ADAPTIVE_WORKER_BUDGET_FACTOR", ".env", "restart service worker"),
    (
        "ADAPTIVE_WORKER_BUDGET_CEILING_TOKENS",
        ".env",
        "restart service worker",
    ),
    ("HARNESS_SOURCE", ".env", "restart service API/worker"),
    ("HARNESS_INDEX_TTL_SECONDS", ".env", "restart service API/worker"),
    ("HARNESS_INDEX_DB_TIMEOUT_SECONDS", ".env", "restart service API/worker"),
    ("EXECUTION_TIMEOUT_SECONDS", ".env", "restart service API/worker"),
    ("EXECUTION_STALE_RUNNING_SECONDS", ".env", "restart service worker/beat"),
    ("GRAPH_RECURSION_LIMIT", ".env", "restart service API/worker"),
    ("CHECKPOINT_ENABLED", ".env", "restart service API/worker"),
    ("LLM_REQUEST_TIMEOUT_SECONDS", ".env", "restart service API/worker"),
    ("LLM_REQUEST_MAX_RETRIES", ".env", "restart service API/worker"),
    ("ROUTER_LLM_MAX_TOKENS", ".env", "restart service API/worker"),
    ("AGENT_LLM_MAX_TOKENS", ".env", "restart service API/worker"),
    ("WORKER_LLM_MAX_TOKENS", ".env", "restart service worker"),
    ("MAX_CONTEXT_TOKENS", ".env", "restart service API/worker"),
)

# Code defaults for the newer env vars (nhóm 1/2/3/4/6/7, 2026-12-10/11).
# Source of truth: app/config.py Settings field defaults — update together
# when a default changes. Used when the var is set nowhere (.env nor
# .env.example): the row then shows value=None + this default, so the
# table never hides a cap that is actually enforced.
_NEW_VAR_DEFAULTS: dict[str, Any] = {
    "MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT": 3,
    "MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY": 3,
    "COST_CAP_EXECUTION_USD": 0.50,
    "COST_CAP_MISSION_DAY_USD": 5.0,
    "COST_CAP_ACCOUNT_DAY_USD": 20.0,
    "COST_CAP_DEGRADED_WORKER_BUDGET_RATIO": 0.5,
    "FRESHNESS_WORK_STATE_MAX_AGE_DAYS": 1.0,
    "ADAPTIVE_WORKER_BUDGET_FACTOR": 1.5,
    "ADAPTIVE_WORKER_BUDGET_CEILING_TOKENS": 600000,
    "ROUTER_LLM_MAX_TOKENS": 512,
    "AGENT_LLM_MAX_TOKENS": 4000,
    "WORKER_LLM_MAX_TOKENS": 8192,
}

# Units for the newer env vars (older env rows keep unit "" as before).
_ENV_VAR_UNITS: dict[str, str] = {
    "MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT": "round",
    "MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY": "DM/user/ngày",
    "COST_CAP_EXECUTION_USD": "USD",
    "COST_CAP_MISSION_DAY_USD": "USD/ngày",
    "COST_CAP_ACCOUNT_DAY_USD": "USD/ngày",
    "COST_CAP_DEGRADED_WORKER_BUDGET_RATIO": "×",
    "FRESHNESS_WORK_STATE_MAX_AGE_DAYS": "ngày",
    "ADAPTIVE_WORKER_BUDGET_FACTOR": "×",
    "ADAPTIVE_WORKER_BUDGET_CEILING_TOKENS": "tokens",
    "ROUTER_LLM_MAX_TOKENS": "tokens",
    "AGENT_LLM_MAX_TOKENS": "tokens",
    "WORKER_LLM_MAX_TOKENS": "tokens",
}

# Context-window shares, read from runtime/context_budget.py when the
# module imports (name -> label). Fractions come from the module, so a
# code change flows through without touching this file.
_CONTEXT_SHARES: tuple[tuple[str, str], ...] = (
    ("SYSTEM_PROMPT_SHARE", "system prompt"),
    ("TOOL_DEFINITIONS_SHARE", "tool definitions"),
    ("SKILLS_SHARE", "skills"),
    ("RETRIEVAL_SHARE", "retrieval"),
    ("HISTORY_SHARE", "history"),
    ("LIVE_TURNS_SHARE", "live turns (trong history)"),
    ("KV_CACHE_SHARE", "KV cache reserve"),
    ("TOOL_RESULT_SHARE", "tool results (mặc định khi max_result_tokens trống)"),
    ("TOTAL_TRIM_SHARE", "auto-trim toàn cửa sổ"),
)

# Fixed caps in runtime/context_budget.py (name -> label).
_CONTEXT_FIXED: tuple[tuple[str, str], ...] = (
    ("ROUTER_PROMPT_TOKENS", "router prompt (cố định, không theo cửa sổ)"),
    ("ROUTER_HISTORY_TOKENS", "router history (cố định, ~30% router prompt)"),
    ("EXECUTION_INPUT_TOKENS", "execution input"),
    ("SESSION_HISTORY_TOKENS", "session-history block"),
    ("LTM_TOKENS", "long-term-memory block"),
    ("OUTPUT_RESERVE_TOKENS", "output reserve"),
    ("AUTO_THINKING_MAX_TOKENS", "auto-thinking cap"),
    ("ROUTE_INSTRUCTION_TOKENS", "flow route prompt"),
)


def _row(
    group: str,
    name: str,
    value: Any,
    source: str,
    change_where: str,
    effective_when: str,
    unit: str = "tokens",
    note: str | None = None,
    default: Any = None,
) -> dict[str, Any]:
    return {
        "group": group,
        "name": name,
        "value": value,
        "unit": unit,
        "source": source,
        "change_where": change_where,
        "effective_when": effective_when,
        "note": note,
        "default": default,
    }


def _yaml_harness_rows(
    settings: AdminUISettings, rows: list[dict[str, Any]], notes: list[str]
) -> None:
    """Groups flow_subgraph / tool_budget / router / loops, per mission YAML."""
    missions, errors = load_yaml_dir(settings.missions_dir)
    notes.extend(errors)
    defaults, defaults_error = _load_defaults(settings)
    if defaults_error:
        notes.append(defaults_error)
    for item in missions:
        data = item["data"]
        mission_id = str(data.get("mission_id") or item["file"])
        harness = data.get("harness") or {}
        src = f"seeds/missions/{item['file']}"
        change = f"sửa {src} rồi re-seed (make seed)"
        # flow_subgraph — mission value, else shared default.
        flow = harness.get("flow_subgraph") or {}
        flow_defaults = (defaults or {}).get("flow_subgraph") or {}
        for key in (
            "enabled",
            "max_steps",
            "max_tool_calls_per_flow",
            "max_interrupts_per_run",
            "max_route_attempts",
        ):
            value = flow.get(key, flow_defaults.get(key))
            rows.append(
                _row(
                    "flow_subgraph",
                    f"{mission_id}.harness.flow_subgraph.{key}",
                    value,
                    src if key in flow else "runtime/harness/defaults.yaml",
                    change,
                    "sau re-seed",
                    unit="",
                    note=None if key in flow else "không khai trong YAML — lấy default chung",
                )
            )
        # tool_budget — one row per capped tool + max_result_tokens.
        budget = harness.get("tool_budget") or {}
        max_calls = budget.get("max_calls") or {}
        for tool_name in sorted(max_calls):
            rows.append(
                _row(
                    "tool_budget",
                    f"{mission_id}.harness.tool_budget.max_calls.{tool_name}",
                    max_calls[tool_name],
                    src,
                    change,
                    "sau re-seed",
                    unit="calls/run",
                )
            )
        max_result = budget.get("max_result_tokens")
        rows.append(
            _row(
                "tool_budget",
                f"{mission_id}.harness.tool_budget.max_result_tokens",
                max_result,
                src,
                change,
                "sau re-seed",
                note=(
                    None
                    if max_result is not None
                    else "bỏ trống — lấy theo tỉ lệ cửa sổ (TOOL_RESULT_SHARE)"
                ),
            )
        )
        # router config.
        router = harness.get("router") or {}
        router_defaults = (defaults or {}).get("router") or {}
        for key in (
            "enabled",
            "hold_seconds",
            "max_pending_turns",
            "max_pending_chars",
            "route_timeout_seconds",
            "fallback_decision",
            "history_turns",
        ):
            value = router.get(key, router_defaults.get(key))
            rows.append(
                _row(
                    "router",
                    f"{mission_id}.harness.router.{key}",
                    value,
                    src if key in router else "runtime/harness/defaults.yaml",
                    change,
                    "sau re-seed",
                    unit="",
                    note=None if key in router else "không khai trong YAML — lấy default chung",
                )
            )
        # harness loops.
        for loop in harness.get("loops") or []:
            if not isinstance(loop, dict):
                continue
            rows.append(
                _row(
                    "loops",
                    f"{mission_id}.harness.loops.{loop.get('id')}",
                    {
                        "cron": loop.get("cron"),
                        "enabled": loop.get("enabled"),
                        "description": loop.get("description"),
                        "input": loop.get("input"),
                    },
                    src,
                    change
                    + " — lưu ý: xóa loop khỏi YAML KHÔNG xóa Schedule row,"
                    " phải disable/delete qua API schedules",
                    "sau re-seed (row mới tạo disabled; row cũ giữ nguyên enabled)",
                    unit="",
                )
            )
        # worker budget — YAML override, else .env default (undecided).
        worker_budget = (data.get("execution") or {}).get("worker_budget")
        if isinstance(worker_budget, dict):
            rows.append(
                _row(
                    "worker_budget",
                    f"{mission_id}.execution.worker_budget.max_tool_calls",
                    worker_budget.get("max_tool_calls"),
                    src,
                    change,
                    "sau re-seed",
                    unit="calls/run",
                )
            )
            rows.append(
                _row(
                    "worker_budget",
                    f"{mission_id}.execution.worker_budget.max_result_tokens",
                    worker_budget.get("max_result_tokens"),
                    src,
                    change,
                    "sau re-seed",
                    note="0 = tắt",
                )
            )
        else:
            example = read_env_file(settings.env_example_path)
            rows.append(
                _row(
                    "worker_budget",
                    f"{mission_id}.execution.worker_budget.max_tool_calls",
                    _env_value("MISSION_RUNTIME_WORKER_MAX_TOOL_CALLS", example),
                    ".env (MISSION_RUNTIME_WORKER_MAX_TOOL_CALLS)",
                    "sửa .env rồi restart worker",
                    "sau restart",
                    unit="calls/run",
                    note="CẢ HAI GIÁ TRỊ ĐỀU LÀ MẶC ĐỊNH CHƯA ĐƯỢC TRAN QUYẾT — YAML đang comment",
                )
            )
            rows.append(
                _row(
                    "worker_budget",
                    f"{mission_id}.execution.worker_budget.max_result_tokens",
                    _env_value("MISSION_RUNTIME_WORKER_MAX_RESULT_TOKENS", example),
                    ".env (MISSION_RUNTIME_WORKER_MAX_RESULT_TOKENS)",
                    "sửa .env rồi restart worker",
                    "sau restart",
                    note="0 = tắt — CẢ HAI GIÁ TRỊ ĐỀU LÀ MẶC ĐỊNH CHƯA ĐƯỢC TRAN QUYẾT",
                )
            )


def _load_defaults(
    settings: AdminUISettings,
) -> tuple[dict[str, Any] | None, str | None]:
    path = settings.harness_defaults_path
    if not path.is_file():
        return None, f"không tìm thấy {path.name} (runtime/harness/defaults.yaml)"
    data, error = load_yaml_file(path)
    return data, error


def _env_value(name: str, example: dict[str, str]) -> Any:
    """Live env value (typed int/float when possible), else .env.example."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = example.get(name)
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


def _env_limit_rows(
    settings: AdminUISettings, rows: list[dict[str, Any]], notes: list[str]
) -> None:
    example = read_env_file(settings.env_example_path)
    if not settings.env_example_path.is_file():
        notes.append("không tìm thấy .env.example — giá trị mặc định không xác định được")
    for name, change_where, effective_when in _ENV_LIMIT_VARS:
        value = _env_value(name, example)
        live = os.environ.get(name) not in (None, "")
        source = ".env (live)" if live else ".env.example (mặc định)"
        rows.append(
            _row(
                "env",
                name,
                value,
                source,
                f"sửa {change_where}",
                effective_when,
                unit=_ENV_VAR_UNITS.get(name, ""),
                note=None if value is not None else "chưa đặt ở đâu — dùng default của code",
                default=_NEW_VAR_DEFAULTS.get(name),
            )
        )


def _context_budget_rows(rows: list[dict[str, Any]], notes: list[str]) -> None:
    """Window shares + fixed caps, computed from runtime/context_budget.py."""
    try:
        import runtime.context_budget as budget
    except Exception as exc:  # noqa: BLE001 — code import must not break /api/limits
        notes.append(f"không import được runtime/context_budget.py ({exc})")
        return
    window = getattr(budget, "MAX_CONTEXT_TOKENS", None)
    if not isinstance(window, int) or window <= 0:
        notes.append("MAX_CONTEXT_TOKENS không xác định được từ runtime/context_budget.py")
        return
    for const_name, label in _CONTEXT_SHARES:
        share = getattr(budget, const_name, None)
        if not isinstance(share, Fraction):
            notes.append(f"{const_name} không đọc được từ runtime/context_budget.py")
            continue
        rows.append(
            _row(
                "context_budget",
                f"{label} ({const_name} = {share})",
                round(share * window),
                f"runtime/context_budget.py:{const_name} × MAX_CONTEXT_TOKENS={window}",
                "sửa code hằng số rồi deploy",
                "sau deploy (đổi window: sau restart)",
                note="đổi MAX_CONTEXT_TOKENS thì tỉ lệ rescale theo",
            )
        )
    for const_name, label in _CONTEXT_FIXED:
        value = getattr(budget, const_name, None)
        rows.append(
            _row(
                "context_budget",
                f"{label} ({const_name})",
                value if isinstance(value, int) else None,
                f"runtime/context_budget.py:{const_name}",
                "sửa code hằng số rồi deploy",
                "sau deploy",
                note=None if isinstance(value, int) else "không đọc được từ code",
            )
        )


def _timeout_retry_rows(rows: list[dict[str, Any]], notes: list[str]) -> None:
    try:
        import runtime.tool_call_enforcement as enforcement

        timeout = getattr(enforcement, "DEFAULT_TOOL_TIMEOUT_SECONDS", None)
        retry = getattr(enforcement, "DEFAULT_TOOL_RETRY_COUNT", None)
    except Exception as exc:  # noqa: BLE001 — code import must not break /api/limits
        notes.append(f"không import được runtime/tool_call_enforcement.py ({exc})")
        return
    rows.append(
        _row(
            "timeout_retry",
            "DEFAULT_TOOL_TIMEOUT_SECONDS (mỗi attempt)",
            timeout if isinstance(timeout, int) else None,
            "runtime/tool_call_enforcement.py:DEFAULT_TOOL_TIMEOUT_SECONDS",
            "sửa code hằng số rồi deploy",
            "sau deploy",
            unit="giây",
        )
    )
    rows.append(
        _row(
            "timeout_retry",
            "DEFAULT_TOOL_RETRY_COUNT (chỉ read tool, lỗi transient)",
            retry if isinstance(retry, int) else None,
            "runtime/tool_call_enforcement.py:DEFAULT_TOOL_RETRY_COUNT",
            "sửa code hằng số rồi deploy",
            "sau deploy",
            unit="lần",
            note="retry_count=1 nghĩa là tối đa 2 attempts; write tool retry_count=0",
        )
    )


def _breaker_rows(rows: list[dict[str, Any]], notes: list[str]) -> None:
    """Budget-stop circuit breaker (item 5) — a code constant, not env."""
    try:
        import runtime.mission_runtime as mission_runtime
    except Exception as exc:  # noqa: BLE001 — code import must not break /api/limits
        notes.append(f"không import được runtime/mission_runtime.py ({exc})")
        return
    limit = getattr(mission_runtime, "BUDGET_STOP_BREAKER_LIMIT", None)
    rows.append(
        _row(
            "circuit_breaker",
            "BUDGET_STOP_BREAKER_LIMIT (budget-stop liên tiếp trên cùng todo trong 1 cycle)",
            limit if isinstance(limit, int) else None,
            "runtime/mission_runtime.py:BUDGET_STOP_BREAKER_LIMIT",
            "sửa code hằng số rồi deploy",
            "sau deploy",
            unit="lần",
            note=(
                "sau từng này lần budget-stop liên tiếp thì todo không được "
                "chain nữa trong cycle đó — todo vẫn mở, cycle sau thử lại"
                if isinstance(limit, int)
                else "không đọc được từ code"
            ),
        )
    )


def _cost_price_rows(rows: list[dict[str, Any]], notes: list[str]) -> None:
    """LLM price table (group 1) — built-in table + long-context tier."""
    try:
        import runtime.llm_cost as llm_cost
    except Exception as exc:  # noqa: BLE001 — code import must not break /api/limits
        notes.append(f"không import được runtime/llm_cost.py ({exc})")
        return
    table = getattr(llm_cost, "DEFAULT_COST_TABLE", None)
    if not isinstance(table, dict) or not table:
        notes.append("DEFAULT_COST_TABLE không đọc được từ runtime/llm_cost.py")
        return
    for model in sorted(table):
        rates = table[model]
        if not isinstance(rates, dict):
            continue
        for key, label in (
            ("input_usd_per_mtok", "input"),
            ("output_usd_per_mtok", "output"),
        ):
            value = rates.get(key)
            rows.append(
                _row(
                    "llm_cost",
                    f"{model} {label} (giá cơ bản, <=100k prompt tokens)",
                    value if isinstance(value, (int, float)) else None,
                    "runtime/llm_cost.py:DEFAULT_COST_TABLE",
                    "sửa code bảng giá, hoặc env LLM_COST_TABLE_JSON (JSON) rồi restart",
                    "sau deploy (JSON override: sau restart)",
                    unit="USD/1M tokens",
                    note=(
                        "model không có trong bảng = $0 ở đây — chi tiêu của nó "
                        "do quota neuron (nhóm 5) quản, không phải USD"
                    ),
                )
            )
    tier_tokens = getattr(llm_cost, "LONG_CONTEXT_TIER_INPUT_TOKENS", None)
    tier_mult = getattr(llm_cost, "LONG_CONTEXT_TIER_MULTIPLIER", None)
    rows.append(
        _row(
            "llm_cost",
            "long-context tier (prompt trên ngưỡng thì cả call tính theo hệ số)",
            tier_mult if isinstance(tier_mult, (int, float)) else None,
            "runtime/llm_cost.py:LONG_CONTEXT_TIER_MULTIPLIER",
            "sửa code hằng số rồi deploy",
            "sau deploy",
            unit="×",
            note=(
                f"ngưỡng {tier_tokens} input tokens — tính thừa, không tính thiếu, có lợi cho cap"
                if isinstance(tier_tokens, int)
                else "không đọc được ngưỡng từ code"
            ),
        )
    )


def cost_view_caps(settings: AdminUISettings) -> dict[str, Any]:
    """Cap values for the /api/cost view (live env -> .env.example -> code default)."""
    example = read_env_file(settings.env_example_path)
    out: dict[str, Any] = {}
    for name in (
        "COST_CAP_EXECUTION_USD",
        "COST_CAP_MISSION_DAY_USD",
        "COST_CAP_ACCOUNT_DAY_USD",
        "MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY",
    ):
        value = _env_value(name, example)
        if value is None:
            value = _NEW_VAR_DEFAULTS.get(name)
        out[name] = value
    return out


def build_limits(settings: AdminUISettings) -> tuple[list[dict[str, Any]], list[str]]:
    """All limit rows + notes about any source that could not be read."""
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    _yaml_harness_rows(settings, rows, notes)
    _env_limit_rows(settings, rows, notes)
    _context_budget_rows(rows, notes)
    _timeout_retry_rows(rows, notes)
    _breaker_rows(rows, notes)
    _cost_price_rows(rows, notes)
    return rows, notes
