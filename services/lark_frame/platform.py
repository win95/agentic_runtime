"""Outbound HTTP for the Lark frame (agent_lark_me, Step 2)."""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request

from runtime.router_budget import FRAME_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

LARK_DOMAIN = "https://open.larksuite.com"
_TIMEOUT_SECONDS = FRAME_TIMEOUT_SECONDS

# Tenant tokens are per Lark app: two apps in one frame must never
# share a cached token (app A's token cannot send as app B).
_tenant_tokens: dict[str, dict] = {}
_tenant_tokens_lock = threading.Lock()


class PlatformError(Exception):
    """The platform call failed (timeout / HTTP error / bad body)."""


def _post_json(
    url: str, payload: dict, headers: dict, timeout: float
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 — body is not JSON
            body = {"detail": exc.reason}
        raise PlatformError(f"{url} -> HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlatformError(f"{url} -> {exc}") from exc


def _get_json(url: str, headers: dict, timeout: float) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 — body is not JSON
            body = {"detail": exc.reason}
        raise PlatformError(f"{url} -> HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlatformError(f"{url} -> {exc}") from exc


def sync_user(
    base_url: str,
    api_key: str,
    *,
    open_id: str,
    union_id: str = "",
    display_name: str = "",
    contact_email: str = "",
    timeout: float = _TIMEOUT_SECONDS,
) -> dict:
    """POST /lark/users/sync — resolve a Lark sender to a platform user."""
    payload: dict = {"provider": "lark", "external_id": open_id}
    if union_id:
        payload["union_id"] = union_id
    if display_name:
        payload["display_name"] = display_name
    if contact_email:
        payload["contact_email"] = contact_email
    status, body = _post_json(
        f"{base_url.rstrip('/')}/lark/users/sync",
        payload,
        {"X-API-Key": api_key},
        timeout,
    )
    if status != 200:
        raise PlatformError(f"/lark/users/sync -> HTTP {status}: {body}")
    return body


def enqueue(
    base_url: str,
    api_key: str,
    *,
    mission_id: str,
    input_data: dict,
    session_id: str,
    user_id: str | None,
    timeout: float = _TIMEOUT_SECONDS,
) -> dict:
    """POST /executions — enqueue one run. Returns the execution record."""
    payload: dict = {
        "mission_id": mission_id,
        "input": input_data,
        "session_id": session_id,
    }
    if user_id:
        payload["user_id"] = user_id
    status, body = _post_json(
        f"{base_url.rstrip('/')}/executions",
        payload,
        {"X-API-Key": api_key},
        timeout,
    )
    if status not in (200, 202):
        raise PlatformError(f"/executions -> HTTP {status}: {body}")
    return body


def route_via_router(
    base_url: str,
    api_key: str,
    *,
    mission_id: str,
    channel: str,
    session_id: str,
    user_id: str | None,
    message: dict,
    sender: dict,
    timeout: float = _TIMEOUT_SECONDS,
) -> tuple[int, dict]:
    """POST /router/route — the fast pre-worker router."""
    payload: dict = {
        "mission_id": mission_id,
        "channel": channel,
        "session_id": session_id,
        "message": message,
        "sender": sender,
    }
    if user_id:
        payload["user_id"] = user_id
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/router/route",
        data=data,
        headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 — body is not JSON
            body = {"detail": exc.reason}
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlatformError(f"/router/route -> {exc}") from exc


def platform_health(base_url: str, timeout: float = 2.0) -> bool:
    """GET /health on the platform (for the frame's /readyz)."""
    try:
        status, _ = _get_json(f"{base_url.rstrip('/')}/health", {}, timeout)
        return status == 200
    except PlatformError:
        return False


def _tenant_access_token(app_id: str, app_secret: str) -> str | None:
    """Service call: one app's tenant token, cached per app_id."""
    with _tenant_tokens_lock:
        cached = _tenant_tokens.get(app_id) or {}
        if cached.get("token") and cached.get("expires_at", 0) > time.time() + 60:
            return cached["token"]
    try:
        _, body = _post_json(
            f"{LARK_DOMAIN}/open-apis/auth/v3/tenant_access_token/internal",
            {"app_id": app_id, "app_secret": app_secret},
            {},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark tenant token fetch failed for app %s: %s", app_id, exc)
        return None
    if body.get("code") != 0:
        logger.warning(
            "Lark tenant token failed for app %s: code=%s", app_id, body.get("code")
        )
        return None
    token = body.get("tenant_access_token")
    if not token:
        return None
    with _tenant_tokens_lock:
        _tenant_tokens[app_id] = {
            "token": token,
            "expires_at": time.time() + int(body.get("expire") or 7200),
        }
    return token


def send_lark_text(
    app_id: str, app_secret: str, *, chat_id: str, text: str
) -> bool:
    """Send a short text message via the Lark API (frame's own sends)."""
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return False
    try:
        status, body = _post_json(
            # receive_id_type is a QUERY parameter on im/v1/messages, not a
            # body field — Lark returns 99992402 "receive_id_type is
            # required" when it is sent in the body (seen live 2026-11-26).
            f"{LARK_DOMAIN}/open-apis/im/v1/messages?receive_id_type=chat_id",
            {
                "receive_id": chat_id,
                "msg_type": "text",
                "content": json.dumps({"text": text}, ensure_ascii=False),
            },
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark send failed: %s", exc)
        return False
    if status != 200 or body.get("code") != 0:
        logger.warning(
            "Lark send failed: HTTP %s code=%s", status, body.get("code")
        )
        return False
    return True


def reply_lark_text(
    app_id: str,
    app_secret: str,
    *,
    message_id: str,
    text: str,
    reply_in_thread: bool = True,
) -> bool:
    """Reply to one Lark message (POST im/v1/messages/:id/reply)."""
    if not message_id:
        return False
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return False
    try:
        status, body = _post_json(
            f"{LARK_DOMAIN}/open-apis/im/v1/messages/{message_id}/reply",
            {
                "msg_type": "text",
                "content": json.dumps({"text": text}, ensure_ascii=False),
                "reply_in_thread": bool(reply_in_thread),
            },
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark reply failed: %s", exc)
        return False
    if status != 200 or body.get("code") != 0:
        logger.warning(
            "Lark reply failed: HTTP %s code=%s", status, body.get("code")
        )
        return False
    return True


def send_or_reply_text(
    app_id: str,
    app_secret: str,
    *,
    chat_id: str,
    text: str,
    message_id: str | None = None,
) -> bool:
    """The frame's one outbound path: reply in thread when the asker's"""
    if message_id and reply_lark_text(
        app_id, app_secret, message_id=message_id, text=text
    ):
        return True
    if not chat_id:
        return False
    return send_lark_text(app_id, app_secret, chat_id=chat_id, text=text)


# Lark codes meaning "the app may not read this contact": scope not
# granted, or the user is outside the app's contact range.
CONTACT_PERMISSION_CODES = frozenset({99991672, 99991679, 41050, 40004})
# Scopes the contact lookup needs (name; email). Without the email
# scope the name still comes back and the email is empty.
CONTACT_SCOPES = ("contact:user.base:readonly", "contact:user.email:readonly")


def fetch_lark_contact(app_id: str, app_secret: str, *, open_id: str) -> dict:
    """GET /open-apis/contact/v3/users/:open_id?user_id_type=open_id."""
    if not open_id:
        return {"error": "open_id is empty", "code": None, "permission": False}
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return {"error": "no tenant token", "code": None, "permission": False}
    try:
        status, body = _get_json(
            f"{LARK_DOMAIN}/open-apis/contact/v3/users/{open_id}?user_id_type=open_id",
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        # HTTP 4xx bodies carry the Lark code too (e.g. 403 + 99991672).
        text = str(exc)
        code = None
        for candidate in CONTACT_PERMISSION_CODES:
            if str(candidate) in text:
                code = candidate
        return {
            "error": text[:300],
            "code": code,
            "permission": code is not None,
        }
    code = body.get("code")
    if status != 200 or code != 0:
        return {
            "error": f"HTTP {status} code={code}",
            "code": code,
            "permission": code in CONTACT_PERMISSION_CODES,
        }
    user = (body.get("data") or {}).get("user") or {}
    return {
        "name": str(user.get("name") or user.get("en_name") or "").strip(),
        "email": str(user.get("enterprise_email") or user.get("email") or "").strip(),
    }


def fetch_bot_open_id(app_id: str, app_secret: str) -> str | None:
    """The bot's own open_id, via GET /open-apis/bot/v3/info."""
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return None
    try:
        status, body = _get_json(
            f"{LARK_DOMAIN}/open-apis/bot/v3/info",
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark bot info fetch failed: %s", exc)
        return None
    if status != 200 or body.get("code") != 0:
        logger.warning(
            "Lark bot info failed: HTTP %s code=%s", status, body.get("code")
        )
        return None
    data = body.get("data") or {}
    bot = data.get("bot") or data
    open_id = bot.get("open_id") or bot.get("openid") or ""
    return open_id or None
