"""Outbound HTTP for the Lark frame (Step 2)."""

from __future__ import annotations

import contextlib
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

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # HTTP status, None when there was no answer


# message_ids of the chat messages this thread sends while a capture is
# open (conversation log: tie the bot's Lark messages to the turn). Sends
# by email (ops alerts, admin cards) are not chat replies and are skipped.
_sent_capture = threading.local()


@contextlib.contextmanager
def capture_sent():
    """Service call: collect message_ids sent to chats in this thread."""
    previous = getattr(_sent_capture, "ids", None)
    ids: list[str] = []
    _sent_capture.ids = ids
    try:
        yield ids
    finally:
        _sent_capture.ids = previous


def _note_sent(data: dict | None) -> None:
    ids = getattr(_sent_capture, "ids", None)
    mid = (data or {}).get("message_id") if isinstance(data, dict) else None
    if ids is not None and mid:
        ids.append(str(mid))


def last_sent() -> str:
    """Service call: the last message_id of this thread's open capture."""
    ids = getattr(_sent_capture, "ids", None)
    return ids[-1] if ids else ""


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
        raise PlatformError(f"{url} -> HTTP {exc.code}: {body}", exc.code) from exc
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
        raise PlatformError(f"{url} -> HTTP {exc.code}: {body}", exc.code) from exc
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
    session_id: str | None,
    user_id: str | None,
    timeout: float = _TIMEOUT_SECONDS,
) -> dict:
    """POST /executions — enqueue one run (no ``session_id`` = a session of its own)."""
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


def execution(base_url: str, api_key: str, execution_id: str, part: str = "") -> dict:
    """GET /executions/{id}, or its ``result``."""
    path = f"/executions/{execution_id}" + (f"/{part}" if part else "")
    _, body = _get_json(f"{base_url.rstrip('/')}{path}", {"X-API-Key": api_key}, _TIMEOUT_SECONDS)
    return body


def cancel_execution(base_url: str, api_key: str, execution_id: str) -> None:
    """POST /executions/{id}/cancel."""
    _post_json(
        f"{base_url.rstrip('/')}/executions/{execution_id}/cancel", {}, {"X-API-Key": api_key},
        _TIMEOUT_SECONDS,
    )


def chat(
    base_url: str,
    api_key: str,
    *,
    mission_id: str,
    message: str,
    context: str,
    chat_id: str,
    user_email: str = "",
    attachments: list[dict] | None = None,
    timeout: float,
) -> dict:
    """POST /chat — one turn, answered in the same request."""
    _, body = _post_json(
        f"{base_url.rstrip('/')}/chat",
        {
            "mission_id": mission_id,
            "message": message,
            "context": context,
            "chat_id": chat_id,
            "user_email": user_email,
            "attachments": attachments or [],
        },
        {"X-API-Key": api_key},
        timeout,
    )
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
    _note_sent(body.get("data"))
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
    _note_sent(body.get("data"))
    return True


def send_or_reply_text(
    app_id: str,
    app_secret: str,
    *,
    chat_id: str,
    text: str,
    message_id: str | None = None,
    in_thread: bool = True,
) -> bool:
    """The frame's one outbound path: reply in thread when the asker's"""
    if message_id and reply_lark_text(
        app_id, app_secret, message_id=message_id, text=text,
        **({} if in_thread else {"reply_in_thread": False}),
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
    return fetch_bot_info(app_id, app_secret).get("open_id") or None


def fetch_bot_info(app_id: str, app_secret: str) -> dict:
    """{"open_id", "app_name"} of the app's bot ({} on failure)."""
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return {}
    try:
        status, body = _get_json(
            f"{LARK_DOMAIN}/open-apis/bot/v3/info",
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark bot info fetch failed: %s", exc)
        return {}
    if status != 200 or body.get("code") != 0:
        logger.warning(
            "Lark bot info failed: HTTP %s code=%s", status, body.get("code")
        )
        return {}
    data = body.get("data") or {}
    bot = body.get("bot") or data.get("bot") or data
    return {
        "open_id": bot.get("open_id") or bot.get("openid") or "",
        "app_name": bot.get("app_name") or "",
    }


# ---------------------------------------------------------------- rich messages
# Cards, card updates, reactions and sends addressed by email. Every call
# is best-effort: failures are logged and returned as None/False, never
# raised, so a Lark hiccup cannot break the frame.


def _request_json(
    method: str, url: str, payload: dict | None, headers: dict, timeout: float
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers)
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 — body is not JSON
            body = {"detail": exc.reason}
        raise PlatformError(f"{url} -> HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlatformError(f"{url} -> {exc}") from exc


def _lark_call(
    app_id: str, app_secret: str, method: str, path: str, payload: dict | None, what: str
) -> dict | None:
    """Service call: one tenant-token Lark API call -> its ``data`` or None."""
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        return None
    try:
        status, body = _request_json(
            method,
            f"{LARK_DOMAIN}{path}",
            payload,
            {"Authorization": f"Bearer {token}"},
            _TIMEOUT_SECONDS,
        )
    except PlatformError as exc:
        logger.warning("Lark %s failed: %s", what, exc)
        return None
    if status != 200 or body.get("code") != 0:
        logger.warning("Lark %s failed: HTTP %s code=%s msg=%s", what, status, body.get("code"), str(body.get("msg"))[:120])
        return None
    return body.get("data") or {}


def send_message(
    app_id: str,
    app_secret: str,
    *,
    receive_id: str,
    receive_id_type: str,
    msg_type: str,
    content: dict,
) -> dict | None:
    """POST im/v1/messages -> message data (message_id, chat_id) or None."""
    data = _lark_call(
        app_id,
        app_secret,
        "POST",
        f"/open-apis/im/v1/messages?receive_id_type={receive_id_type}",
        {
            "receive_id": receive_id,
            "msg_type": msg_type,
            "content": json.dumps(content, ensure_ascii=False),
        },
        "send",
    )
    if receive_id_type == "chat_id":
        _note_sent(data)
    return data


def reply_message(
    app_id: str,
    app_secret: str,
    *,
    message_id: str,
    msg_type: str,
    content: dict,
    reply_in_thread: bool = True,
) -> dict | None:
    """POST im/v1/messages/:id/reply -> message data or None."""
    if not message_id:
        return None
    data = _lark_call(
        app_id,
        app_secret,
        "POST",
        f"/open-apis/im/v1/messages/{message_id}/reply",
        {
            "msg_type": msg_type,
            "content": json.dumps(content, ensure_ascii=False),
            "reply_in_thread": bool(reply_in_thread),
        },
        "reply",
    )
    _note_sent(data)
    return data


def send_or_reply_card(
    app_id: str,
    app_secret: str,
    *,
    chat_id: str,
    card: dict,
    message_id: str | None = None,
    in_thread: bool = True,
) -> str | None:
    """Reply with a card in the asker's thread, else post it; -> message_id."""
    data = None
    if message_id:
        data = reply_message(
            app_id, app_secret, message_id=message_id, msg_type="interactive", content=card,
            reply_in_thread=in_thread,
        )
    if data is None and chat_id:
        data = send_message(
            app_id,
            app_secret,
            receive_id=chat_id,
            receive_id_type="chat_id",
            msg_type="interactive",
            content=card,
        )
    return (data or {}).get("message_id") if data is not None else None


def push_follow_ups(app_id: str, app_secret: str, *, message_id: str, texts: list[str]) -> bool:
    """Suggestion bubbles under a bot message (1-1 chats, its latest message)."""
    items = [{"content": t[:200]} for t in texts if t.strip()][:3]
    if not message_id or not items:
        return False
    return _lark_call(
        app_id, app_secret, "POST",
        f"/open-apis/im/v1/messages/{message_id}/push_follow_up",
        {"follow_ups": items}, "follow-up bubbles",
    ) is not None


def send_card_to_email(
    app_id: str, app_secret: str, *, email: str, card: dict
) -> dict | None:
    """DM a card to a user by email -> {message_id, chat_id} or None."""
    return send_message(
        app_id,
        app_secret,
        receive_id=email,
        receive_id_type="email",
        msg_type="interactive",
        content=card,
    )


def send_text_to_email(app_id: str, app_secret: str, *, email: str, text: str) -> dict | None:
    """DM a plain text to a user by email -> message data or None."""
    return send_message(
        app_id,
        app_secret,
        receive_id=email,
        receive_id_type="email",
        msg_type="text",
        content={"text": text},
    )


def patch_card(app_id: str, app_secret: str, *, message_id: str, card: dict) -> bool:
    """PATCH im/v1/messages/:id with a new card (card needs update_multi)."""
    if not message_id:
        return False
    return (
        _lark_call(
            app_id,
            app_secret,
            "PATCH",
            f"/open-apis/im/v1/messages/{message_id}",
            {"content": json.dumps(card, ensure_ascii=False)},
            "card update",
        )
        is not None
    )


def add_reaction(app_id: str, app_secret: str, *, message_id: str, emoji_type: str) -> str | None:
    """Add an emoji reaction to a message -> reaction_id or None."""
    if not message_id or not emoji_type:
        return None
    data = _lark_call(
        app_id,
        app_secret,
        "POST",
        f"/open-apis/im/v1/messages/{message_id}/reactions",
        {"reaction_type": {"emoji_type": emoji_type}},
        "reaction add",
    )
    return (data or {}).get("reaction_id") if data is not None else None


def delete_reaction(app_id: str, app_secret: str, *, message_id: str, reaction_id: str) -> bool:
    """Remove one reaction this app added."""
    if not message_id or not reaction_id:
        return False
    return (
        _lark_call(
            app_id,
            app_secret,
            "DELETE",
            f"/open-apis/im/v1/messages/{message_id}/reactions/{reaction_id}",
            None,
            "reaction delete",
        )
        is not None
    )


def open_id_for_email(app_id: str, app_secret: str, *, email: str) -> str | None:
    """This app's open_id for a user email (contact batch_get_id) or None."""
    if not email:
        return None
    data = _lark_call(
        app_id,
        app_secret,
        "POST",
        "/open-apis/contact/v3/users/batch_get_id?user_id_type=open_id",
        {"emails": [email]},
        "open_id lookup",
    )
    for user in (data or {}).get("user_list") or []:
        if (user.get("email") or "").lower() == email.lower() and user.get("user_id"):
            return user["user_id"]
    return None


def download_message_resource(
    app_id: str, app_secret: str, *, message_id: str, key: str, kind: str, max_bytes: int
) -> bytes:
    """GET im/v1/messages/:id/resources/:key?type=file|image -> bytes.

    Raises PlatformError (scope missing, too large, network)."""
    token = _tenant_access_token(app_id, app_secret)
    if token is None:
        raise PlatformError("no tenant token")
    req = urllib.request.Request(
        f"{LARK_DOMAIN}/open-apis/im/v1/messages/{message_id}/resources/{key}?type={kind}",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            if (resp.headers.get("Content-Type") or "").startswith("application/json"):
                body = json.loads(resp.read().decode("utf-8") or "{}")
                raise PlatformError(f"resource download: code={body.get('code')} {str(body.get('msg'))[:120]}")
            data = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            body = {}
        raise PlatformError(f"resource download: HTTP {exc.code} code={body.get('code')} {str(body.get('msg'))[:120]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlatformError(f"resource download: {exc}") from exc
    if len(data) > max_bytes:
        raise PlatformError(f"file lớn hơn {max_bytes // (1024 * 1024)}MB")
    return data
