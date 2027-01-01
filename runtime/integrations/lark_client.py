"""Lark client for the worker side (send / update card / reply)."""

from __future__ import annotations

import json
import logging
import os
import uuid

from runtime.env_secrets import getenv_secret

logger = logging.getLogger(__name__)

LARK_DOMAIN = "https://open.larksuite.com"

# One shared client per process — the SDK caches the tenant token
# inside it, so rebuilding per call would re-fetch the token each time.
_client = None


def _build_client():
    """Build the SDK client, or raise a clear error when unusable."""
    app_id = os.environ.get("LARK_APP_ID", "").strip()
    app_secret = getenv_secret("LARK_APP_SECRET")
    if not app_id or not app_secret:
        raise RuntimeError(
            "LARK_APP_ID / LARK_APP_SECRET are not set — add the agent's "
            "own Custom App credentials to .env (Step 1 of the lark_me plan); "
            "Lark tools stay unavailable until then"
        )
    try:
        import lark_oapi as lark
    except ImportError as exc:  # pragma: no cover - missing optional dep
        raise RuntimeError(
            "lark-oapi is not installed — run `pip install -r requirements.txt`"
        ) from exc
    return (
        lark.Client.builder()
        .app_id(app_id)
        .app_secret(app_secret)
        .domain(LARK_DOMAIN)
        .build()
    )


def get_client():
    """The shared SDK client (built lazily, once per process)."""
    global _client
    if _client is None:
        _client = _build_client()
    return _client


def _check(resp, *, what: str) -> dict | None:
    """None when the Lark call succeeded, else a structured error dict."""
    code = getattr(resp, "code", None)
    if code == 0:
        return None
    msg = str(getattr(resp, "msg", "") or "")[:500]
    logger.warning("Lark %s failed: code=%s msg=%s", what, code, msg)
    return {"error": f"lark {what} failed (code {code}): {msg}"}


def _content_text(msg_type: str, text: str) -> str:
    """The ``content`` JSON string for a text / card message."""
    if msg_type == "text":
        return json.dumps({"text": text}, ensure_ascii=False)
    # Card content arrives as a ready-made JSON string; pass it through.
    return text


def send_message(
    *,
    receive_id: str,
    receive_id_type: str = "chat_id",
    msg_type: str = "text",
    text: str = "",
    uuid_str: str | None = None,
) -> dict:
    """POST /open-apis/im/v1/messages — send a message to a chat/user."""
    if not receive_id or not receive_id.strip():
        return {"error": "receive_id must not be empty"}
    if receive_id_type not in ("chat_id", "user_id", "open_id"):
        return {"error": f"unknown receive_id_type: {receive_id_type}"}
    if msg_type not in ("text", "interactive"):
        return {"error": f"unsupported msg_type: {msg_type}"}
    if not text:
        return {"error": "text must not be empty"}
    try:
        client = get_client()
        from lark_oapi.api.im.v1 import model
    except RuntimeError as exc:
        return {"error": str(exc)}
    body = (
        model.CreateMessageRequestBody.builder()
        .receive_id(receive_id.strip())
        .msg_type(msg_type)
        .content(_content_text(msg_type, text))
        .uuid(uuid_str or uuid.uuid4().hex)
        .build()
    )
    req = (
        model.CreateMessageRequest.builder()
        .receive_id_type(receive_id_type)
        .request_body(body)
        .build()
    )
    try:
        resp = client.im.v1.message.create(req)
    except Exception as exc:  # noqa: BLE001 — provider failure is data
        logger.warning("Lark send_message raised: %s", exc)
        return {"error": f"lark send_message raised: {exc}"[:500]}
    err = _check(resp, what="send_message")
    if err is not None:
        return err
    data = resp.data
    return {
        "message_id": getattr(data, "message_id", None),
        "chat_id": getattr(data, "chat_id", None),
        "root_id": getattr(data, "root_id", None),
    }


def update_card(*, message_id: str, card_json: str) -> dict:
    """PATCH /open-apis/im/v1/messages/:message_id — update a card in place."""
    if not message_id or not message_id.strip():
        return {"error": "message_id must not be empty"}
    if not card_json:
        return {"error": "card_json must not be empty"}
    try:
        client = get_client()
        from lark_oapi.api.im.v1 import model
    except RuntimeError as exc:
        return {"error": str(exc)}
    req = (
        model.PatchMessageRequest.builder()
        .message_id(message_id.strip())
        .request_body(model.PatchMessageRequestBody.builder().content(card_json).build())
        .build()
    )
    try:
        resp = client.im.v1.message.patch(req)
    except Exception as exc:  # noqa: BLE001 — provider failure is data
        logger.warning("Lark update_card raised: %s", exc)
        return {"error": f"lark update_card raised: {exc}"[:500]}
    err = _check(resp, what="update_card")
    if err is not None:
        return err
    return {"message_id": message_id.strip()}


def reply_message(
    *,
    message_id: str,
    msg_type: str = "text",
    text: str = "",
    reply_in_thread: bool = True,
    uuid_str: str | None = None,
) -> dict:
    """POST /open-apis/im/v1/messages/:message_id/reply."""
    if not message_id or not message_id.strip():
        return {"error": "message_id must not be empty"}
    if not text:
        return {"error": "text must not be empty"}
    if msg_type not in ("text", "interactive"):
        return {"error": f"unsupported msg_type: {msg_type}"}
    try:
        client = get_client()
        from lark_oapi.api.im.v1 import model
    except RuntimeError as exc:
        return {"error": str(exc)}
    body = (
        model.ReplyMessageRequestBody.builder()
        .msg_type(msg_type)
        .content(_content_text(msg_type, text))
        .reply_in_thread(reply_in_thread)
        .uuid(uuid_str or uuid.uuid4().hex)
        .build()
    )
    req = (
        model.ReplyMessageRequest.builder()
        .message_id(message_id.strip())
        .request_body(body)
        .build()
    )
    try:
        resp = client.im.v1.message.reply(req)
    except Exception as exc:  # noqa: BLE001 — provider failure is data
        logger.warning("Lark reply_message raised: %s", exc)
        return {"error": f"lark reply_message raised: {exc}"[:500]}
    err = _check(resp, what="reply_message")
    if err is not None:
        return err
    data = resp.data
    return {
        "message_id": getattr(data, "message_id", None),
        "root_id": getattr(data, "root_id", None),
    }
