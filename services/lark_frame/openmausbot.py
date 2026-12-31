"""Minimal client for forwarding Lark events into an OpenMausBot container.

OpenMausBot's webhook receiver listens on loopback by default. Inside the
compose stack it is exposed to the frame as a Unix socket on a shared volume,
so no TCP port has to be published between the two containers.
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class UnixHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection that dials a Unix domain socket."""

    def __init__(self, socket_path: str, timeout: float = 10.0):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


def _load_credential(credential_file: str | Path, bot: str | None = None) -> dict:
    data = json.loads(Path(credential_file).read_text(encoding="utf-8"))
    # Manifest form: {"default": "...", "routes": {"Bot": {...credential...}}}
    routes = data.get("routes")
    if isinstance(routes, dict):
        name = bot or data.get("default")
        if name and name in routes and isinstance(routes[name], dict):
            return routes[name]
        if not bot and routes:
            # fall back to first route
            first = next(iter(routes.values()))
            if isinstance(first, dict):
                return first
        raise ValueError(f"No OpenMausBot webhook credential for bot {bot!r}")
    return data


def webhook_path(credential_file: str | Path, bot: str | None = None) -> str:
    """Read the hook path (including its secret) written by the bootstrap."""
    data = _load_credential(credential_file, bot)
    raw = data.get("url") or ""
    if not raw:
        endpoint = (data.get("endpoint") or "").rstrip("/")
        secret = data.get("secret") or ""
        raw = f"{endpoint}/{secret}" if endpoint and secret else ""
    if not raw:
        raise ValueError("OpenMausBot webhook credential has no url")
    path = urlparse(raw).path
    if not path.startswith("/hooks/"):
        raise ValueError("OpenMausBot webhook credential is not a /hooks/ URL")
    return path


def deliver(
    socket_path: str,
    credential_file: str | Path,
    payload: dict,
    delivery_id: str,
    timeout: float = 10.0,
    bot: str | None = None,
) -> dict:
    """POST one event to OpenMausBot. Returns its JSON receipt."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": str(len(body)),
        "Idempotency-Key": delivery_id,
        "X-Webhook-Event": payload.get("event") or "lark.message",
    }
    conn = UnixHTTPConnection(socket_path, timeout=timeout)
    try:
        conn.request("POST", webhook_path(credential_file, bot), body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        if response.status != 202:
            raise RuntimeError(f"OpenMausBot webhook returned {response.status}: {raw[:200]}")
        result = json.loads(raw or "{}")
        if not isinstance(result, dict):
            raise RuntimeError("OpenMausBot webhook returned a non-object receipt")
        return result
    finally:
        conn.close()


def deliver_with_retry(
    socket_path: str,
    credential_file: str | Path,
    payload: dict,
    delivery_id: str,
    *,
    timeout: float = 30.0,
    attempts: int = 3,
    bot: str | None = None,
    on_retry=None,
    pause: float = 2.0,
) -> dict:
    """``deliver`` again on a timeout / connection error, with the same delivery id.

    OpenMausBot keys runs by (webhook, delivery id): a repeat of a delivery it
    already accepted returns that run's receipt (outcome ``duplicate``) instead
    of starting a second run. So a slow OpenMausBot (its process stalls on disk
    writes) costs a retry, not a lost answer. A non-202 answer is not retried.
    """
    attempts = max(1, int(attempts))
    for attempt in range(1, attempts + 1):
        try:
            return deliver(
                socket_path, credential_file, payload, delivery_id,
                timeout=timeout, bot=bot,
            )
        except OSError as exc:  # TimeoutError, refused, socket missing
            if attempt == attempts:
                raise
            if on_retry is not None:
                on_retry(attempt, exc)
            time.sleep(pause)
    raise AssertionError("unreachable")


def _api_headers(token_file: str | Path | None) -> dict[str, str]:
    if token_file and Path(token_file).is_file():
        token = Path(token_file).read_text(encoding="utf-8").strip()
        if token:
            return {"Authorization": f"Bearer {token}"}
    return {}


def fetch_thread_limit(api_base: str, token_file: str | Path | None = None) -> int | None:
    """OpenMausBot's ``threads.maxConcurrentPerBot`` (None = unset or unreadable).

    Unset means OpenMausBot picks its own default from RAM; lark-frame then
    keeps its configured LARK_BOT_MAX_INFLIGHT.
    """
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/api/config", headers=_api_headers(token_file)
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 — caller keeps its own limit
        logger.warning("OpenMausBot config read failed: %s", str(exc)[:200])
        return None
    value = ((data or {}).get("threads") or {}).get("maxConcurrentPerBot")
    return value if isinstance(value, int) and value > 0 else None


def bot_id(credential_file: str | Path, bot: str) -> str:
    """OpenMausBot's id of a bot, from the manifest its bootstrap wrote."""
    found = str(_load_credential(credential_file, bot).get("botId") or "")
    if not found:
        raise ValueError(f"OpenMausBot manifest has no botId for {bot!r}")
    return found


def _routines_api(
    api_base: str,
    token_file: str | Path | None,
    path: str = "",
    method: str = "GET",
    body: dict | None = None,
) -> dict:
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/api/routines{path}",
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={**_api_headers(token_file), "Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_routines(
    api_base: str, token_file: str | Path | None, *, since: float
) -> tuple[list[dict], list[dict]]:
    """Every schedule, and the runs scheduled for ``since`` (epoch seconds) or later, up to now."""
    query = f"?from={int(since * 1000)}&to={int(time.time() * 1000) + 60_000}"
    data = _routines_api(api_base, token_file, query)
    return data.get("routines") or [], data.get("runs") or []


def set_routine_enabled(
    api_base: str, token_file: str | Path | None, routine_id: str, enabled: bool
) -> None:
    _routines_api(api_base, token_file, f"/{routine_id}", "PATCH", {"enabled": enabled})


def run_routine(api_base: str, token_file: str | Path | None, routine_id: str) -> None:
    """Run now, whatever its schedule (a paused one too)."""
    _routines_api(api_base, token_file, f"/{routine_id}/run", "POST", {})


def wait_for_output(
    api_base: str,
    run_id: str,
    timeout: float = 180.0,
    interval: float = 1.0,
    token_file: str | Path | None = None,
) -> str | None:
    """Poll /api/routines until the webhook run finishes; return its output."""
    url = f"{api_base.rstrip('/')}/api/routines"
    request = urllib.request.Request(url, headers=_api_headers(token_file))
    deadline = time.monotonic() + max(1.0, timeout)
    warned = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))
            runs = data.get("runs") or []
            run = next((item for item in runs if item.get("id") == run_id), None)
            if run is not None:
                status = str(run.get("status") or "")
                if status in ("completed", "failed", "cancelled", "canceled", "error"):
                    output = str(run.get("output") or "").strip()
                    if output:
                        return output
                    if status != "completed":
                        return f"OpenMausBot không hoàn tất được (trạng thái: {status})."
                    return None
        except Exception as exc:  # noqa: BLE001 — keep polling
            if not warned:
                warned = True
                logger.warning("OpenMausBot result poll failed: %s", str(exc)[:200])
        time.sleep(interval)
    return None
