"""Lark tools (Layer 5) — for the agent_lark_me agent.

Native Lark messaging via the official ``lark-oapi`` SDK, wrapped by
``runtime/integrations/lark_client.py``. The client is imported lazily
and the App ID / Secret are read from the environment at call time, so
importing this module never fails when the SDK or the credentials are
missing — the agent gets a structured error dict instead, per the
codebase's tool-failure pattern.

Capability: ``lark_messaging``. These are the 7 WRITE tools only —
they are NOT read-only. The 2 reads (``lark_get_group``,
``lark_get_history``) are served by the official Lark MCP server
(P1) and registered under the same names by
``runtime/tools/mcp_adapter.py`` — they no longer live here.
``lark_update_group`` renames a group, so it carries
``destructive_target_args=("chat_id",)`` — the guard hook still
checks the target (input chat or a group this run created) — but NOT
human approval (``requires_approval=False``): a Lark user has no way
to approve on the platform, and the guard + agent scope are the
authorization (P1-2). ``lark_create_group`` and ``lark_add_members``
carry no destructive target args, so they were never approval-gated
in the first place.
"""

from __future__ import annotations

from langchain_core.tools import tool

from runtime.integrations import lark_card, lark_client
from runtime.tools.registry import registry

_MAX_TEXT_CHARS = 4000


def _err(name: str, result: dict) -> dict:
    """Attach the tool name + provenance to a client error dict."""
    out = dict(result)
    out.setdefault("tool", name)
    out.setdefault("stub", False)
    out.setdefault("provenance", f"lark:{name}")
    return out


@tool
def lark_create_group(
    name: str,
    description: str = "",
    user_id_list: list[str] | None = None,
) -> dict:
    """Create a Lark group chat for an incident alert.

    Returns {"chat_id", "name"} — the new group's id, needed to send
    the alert card into it and to rename it when resolved.
    """
    result = lark_client.create_group(name=name, description=description, user_id_list=user_id_list)
    if "error" in result:
        return _err("lark_create_group", result)
    return {**result, "stub": False, "provenance": "lark:create_group"}


@tool
def lark_send_message(
    receive_id: str,
    receive_id_type: str = "chat_id",
    msg_type: str = "text",
    text: str = "",
) -> dict:
    """Send a Lark message to a chat or user.

    ``receive_id_type`` is chat_id / user_id / open_id; ``msg_type`` is
    text or interactive (card — ``text`` is then the full card JSON
    string). Text is capped at 4000 chars so one call cannot flood the
    chat. Returns {"message_id", "chat_id", "root_id"}.
    """
    if len(text or "") > _MAX_TEXT_CHARS:
        return {
            "error": f"text is too long ({len(text)} chars, max {_MAX_TEXT_CHARS})",
            "tool": "lark_send_message",
            "stub": False,
            "provenance": "lark:send_message",
        }
    result = lark_client.send_message(
        receive_id=receive_id,
        receive_id_type=receive_id_type,
        msg_type=msg_type,
        text=text,
    )
    if "error" in result:
        return _err("lark_send_message", result)
    return {**result, "stub": False, "provenance": "lark:send_message"}


@tool
def lark_send_card(
    title: str,
    body: str,
    receive_id: str = "",
    receive_id_type: str = "open_id",
    template: str = "blue",
    buttons: list[dict] | None = None,
    action_buttons: list[dict] | None = None,
) -> dict:
    """Send a Lark interactive card built from structured fields.

    ``title`` is the card header, ``body`` is markdown (lark_md),
    ``template`` the header colour (blue, green, orange, red, ...),
    ``buttons`` up to 4 link buttons ``{"text", "url": "https://..."}``.
    ``action_buttons`` (phase 3, F11) is a list of callback buttons
    ``{"text", "value": {...}}`` — tapping one sends the value back
    to the frame's card-action callback. Leave ``receive_id`` empty
    to send to the person this run is talking to (their open_id); a
    chat_id / open_id outside this run's scope is refused. Returns
    {"message_id", "chat_id", "root_id"}.
    """
    card_json, problem = lark_card.build_card(
        title, body, template, buttons, action_buttons=action_buttons
    )
    if problem:
        return {
            "error": problem,
            "tool": "lark_send_card",
            "stub": False,
            "provenance": "lark:send_card",
        }
    result = lark_client.send_message(
        receive_id=receive_id,
        receive_id_type=receive_id_type,
        msg_type="interactive",
        text=card_json,
    )
    if "error" in result:
        return {**result, "tool": "lark_send_card", "stub": False, "provenance": "lark:send_card"}
    return {**result, "stub": False, "provenance": "lark:send_card"}


@tool
def lark_upload_image(image_base64: str, image_type: str = "message") -> dict:
    """Upload an image to Lark for use in a card.

    ``image_base64`` is the image bytes as base64. Returns
    {"image_key"} — the key to put in the card JSON. Only needed when
    a card carries an image; plain cards skip this tool.
    """
    import base64

    try:
        raw = base64.b64decode(image_base64, validate=True)
    except Exception:
        return {
            "error": "image_base64 is not valid base64",
            "tool": "lark_upload_image",
            "stub": False,
            "provenance": "lark:upload_image",
        }
    result = lark_client.upload_image(image_bytes=raw, image_type=image_type)
    if "error" in result:
        return _err("lark_upload_image", result)
    return {**result, "stub": False, "provenance": "lark:upload_image"}


@tool
def lark_add_members(
    chat_id: str,
    member_ids: list[str],
    member_id_type: str = "open_id",
) -> dict:
    """Add members to a Lark group chat.

    ``member_ids`` are open_ids (default) / user_ids / union_ids — the
    roster in skill `agent-lark` maps a team name to open_ids. Returns
    {"chat_id", "invalid_id_list"}; a partially-invalid list still
    succeeds and reports the invalid ids.
    """
    result = lark_client.add_members(
        chat_id=chat_id, member_ids=member_ids, member_id_type=member_id_type
    )
    if "error" in result:
        return _err("lark_add_members", result)
    return {**result, "stub": False, "provenance": "lark:add_members"}


@tool
def lark_reply_message(
    message_id: str,
    msg_type: str = "text",
    text: str = "",
    reply_in_thread: bool = True,
) -> dict:
    """Reply to a Lark message, in its thread by default.

    Use for the ask-answer flow: reply to the exact message the user
    sent (``root_id`` threads the reply). Returns
    {"message_id", "root_id"}.
    """
    if len(text or "") > _MAX_TEXT_CHARS:
        return {
            "error": f"text is too long ({len(text)} chars, max {_MAX_TEXT_CHARS})",
            "tool": "lark_reply_message",
            "stub": False,
            "provenance": "lark:reply_message",
        }
    result = lark_client.reply_message(
        message_id=message_id,
        msg_type=msg_type,
        text=text,
        reply_in_thread=reply_in_thread,
    )
    if "error" in result:
        return _err("lark_reply_message", result)
    return {**result, "stub": False, "provenance": "lark:reply_message"}


@tool
def lark_update_group(
    chat_id: str,
    name: str | None = None,
    description: str | None = None,
) -> dict:
    """Rename / edit a Lark group chat (marks an incident resolved).

    Returns {"chat_id", "ok": True}. The agent may only rename a group
    this run created — enforced by LarkAgent.scope_tool, not by this
    tool alone.
    """
    result = lark_client.update_group(chat_id=chat_id, name=name, description=description)
    if "error" in result:
        return _err("lark_update_group", result)
    return {**result, "stub": False, "provenance": "lark:update_group"}


# Register the 6 write tools under the lark_messaging capability.
# The 2 reads (lark_get_group, lark_get_history) are MCP-served now
# (P1) — registered by mcp_adapter under the same names, not here.
# update_group carries its destructive target so the guard hook
# checks it — but no human approval (requires_approval=False): the
# operator is a Lark user who cannot approve on the platform, and
# the guard + LarkAgent scope already authorize the call (P1-2).
registry.register(
    lark_create_group,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_send_message,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_send_card,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_upload_image,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_add_members,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_reply_message,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
)
registry.register(
    lark_update_group,
    capability="lark_messaging",
    permission="lark:write",
    timeout_seconds=60,
    read_only=False,
    destructive_target_args=("chat_id",),
    requires_approval=False,
)
