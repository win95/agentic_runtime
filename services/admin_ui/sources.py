"""File / log / platform-API readers — all read-only, all failure-tolerant.

Every function here returns its data plus an explicit error reason
instead of raising, so endpoints can report ``unavailable`` rather
than crash. Nothing in this module writes a file, a key, or a row.
Secrets: env *values* whose name looks like a secret are never
returned (see ``SECRET_NAME_HINTS``); only set/unset is reported.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import yaml

from services.admin_ui.config import AdminUISettings, _parse_env_text

logger = logging.getLogger(__name__)


def is_secret_name(name: str) -> bool:
    """True when ``name`` looks like a secret variable.

    Matched on whole ``_``-separated segments (``KEY`` / ``SECRET`` /
    ``TOKEN`` / ``PASSWORD``) so ``MAX_CONTEXT_TOKENS`` (segments
    ``MAX``/``CONTEXT``/``TOKENS``) is NOT a secret while
    ``LARK_VERIFICATION_TOKEN`` is. ``*_FILE`` variables hold a path
    to a secret file, not the secret itself.
    """
    upper = name.upper()
    if upper.endswith("_FILE"):
        return False
    segments = upper.split("_")
    return any(seg in ("KEY", "SECRET", "TOKEN", "PASSWORD") for seg in segments)


def load_yaml_file(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Parse one YAML file. Returns ``(data, None)`` or ``(None, reason)``."""
    try:
        text = path.read_text()
    except OSError as exc:
        return None, f"không đọc được {path.name} ({exc})"
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return None, f"{path.name} lỗi YAML ({exc})"
    if not isinstance(data, dict):
        return None, f"{path.name} không phải một YAML mapping"
    return data, None


def load_yaml_dir(
    directory: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """All ``*.yaml`` files in ``directory`` (sorted by name).

    Returns ``(items, errors)`` where each item is
    ``{"file": <name>, "path": <relative>, "data": <parsed>}``.
    A broken file is skipped with its error recorded, never fatal.
    """
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    if not directory.is_dir():
        return [], [f"thư mục {directory} không tồn tại"]
    for path in sorted(directory.glob("*.yaml")):
        data, error = load_yaml_file(path)
        if error is not None:
            errors.append(error)
            continue
        items.append({"file": path.name, "path": str(path), "data": data})
    return items, errors


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a ``.env``-style file (empty dict when missing/unreadable)."""
    try:
        return _parse_env_text(path.read_text())
    except OSError:
        return {}


def parse_mcp_capabilities(raw: str | None) -> dict[str, Any] | None:
    """Parse a ``*_MCP_TOOL_CAPABILITIES`` JSON value (None when absent/bad)."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


# --- Log tail + router-metrics / drift parsing ------------------------------

_ROUTER_METRICS_RE = re.compile(
    r"router\.metrics decision=(?P<decision>\S+)"
    r" latency_ms=(?P<latency>[\d.]+)"
    r"(?: prompt_tokens_est=(?P<tokens>\d+))?"
    r"(?: fallback=(?P<fallback>\S+))?"
)


def tail_log_lines(path: str, max_bytes: int = 200_000) -> list[str] | None:
    """Last lines of a log file (``None`` when no path / unreadable).

    Reads only the tail (``max_bytes``) so a multi-GB log cannot fill
    memory. Returns lines without trailing newlines.
    """
    if not path:
        return None
    try:
        file_path = Path(path)
        size = file_path.stat().st_size
        with file_path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
                handle.readline()  # drop the partial first line
            text = handle.read().decode("utf-8", errors="replace")
    except OSError as exc:
        logger.warning("admin-ui cannot read log %s: %s", path, exc)
        return None
    return text.splitlines()


def parse_router_metrics(lines: list[str]) -> dict[str, Any]:
    """Aggregate ``router.metrics`` log lines (same shape as the in-memory
    ``RouterMetrics.snapshot()`` in ``runtime/router/metrics.py``).

    Explicitly log-derived, NOT live: the in-memory counters reset on
    API restart and live in the API process only, so the log lines are
    the only durable part. Callers must label the numbers as such.
    """
    decisions: dict[str, int] = {}
    latencies: list[float] = []
    fallback_count = 0
    prompt_tokens_total = 0
    matched = 0
    for line in lines:
        match = _ROUTER_METRICS_RE.search(line)
        if not match:
            continue
        matched += 1
        decision = match.group("decision")
        decisions[decision] = decisions.get(decision, 0) + 1
        try:
            latencies.append(float(match.group("latency")))
        except (TypeError, ValueError):
            pass
        tokens = match.group("tokens")
        if tokens:
            prompt_tokens_total += int(tokens)
        fallback = match.group("fallback")
        if fallback and fallback != "-":
            fallback_count += 1
    total = sum(decisions.values())
    latencies.sort()
    p95: float | None = None
    if latencies:
        idx = min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))
        p95 = round(latencies[idx], 1)
    return {
        "total": total,
        "matched_lines": matched,
        "decisions": decisions,
        "decision_rate": {
            name: (count / total if total else 0.0)
            for name, count in decisions.items()
        },
        "fallback_count": fallback_count,
        "fallback_rate": (fallback_count / total if total else 0.0),
        "p95_latency_ms": p95,
        "prompt_tokens_total_est": prompt_tokens_total,
    }


def grep_log_lines(lines: list[str], needle: str, limit: int = 5) -> list[str]:
    """Last ``limit`` lines containing ``needle`` (case-insensitive)."""
    needle_lower = needle.lower()
    found = [line for line in lines if needle_lower in line.lower()]
    return found[-limit:]


# --- Platform API (server-side, API key never leaves the server) ------------

def platform_get(
    settings: AdminUISettings, path: str, params: dict[str, Any] | None = None
) -> tuple[int | None, Any, str | None]:
    """GET one platform-admin endpoint. Returns ``(status, json, error)``.

    ``error`` is set (and ``status``/``json`` are ``None``) when the API
    is unreachable or answers non-JSON. The API key travels only in
    the server-side ``X-API-Key`` header, never in a response.
    """
    import httpx

    url = settings.api_base_url.rstrip("/") + path
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    try:
        # trust_env=False: the VM's default no_proxy carries bracketed
        # IPv6 entries that httpx cannot parse (InvalidURL ":1]") —
        # the admin-ui calls the platform API directly and never
        # needs a proxy (same quirk as the BE OIDC client).
        with httpx.Client(
            timeout=5.0, headers=headers, trust_env=False
        ) as client:
            response = client.get(url, params=params)
    except httpx.HTTPError as exc:
        detail = f"{type(exc).__name__}: {exc}".replace("\n", " ")
        if len(detail) > 300:
            detail = detail[:300].rstrip() + " …"
        return None, None, f"không tới được API {url} ({detail})"
    try:
        payload = response.json()
    except ValueError:
        return (
            response.status_code,
            None,
            f"API {path} trả về nội dung không phải JSON (HTTP {response.status_code})",
        )
    if response.status_code >= 400:
        return (
            response.status_code,
            payload,
            f"API {path} trả HTTP {response.status_code}",
        )
    return response.status_code, payload, None
