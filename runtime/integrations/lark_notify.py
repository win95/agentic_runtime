"""Worker-side failure notifier for Lark executions (D-LARK-16)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

LARK_MISSION_ID = "agent_lark_me_mission"
# Every mission whose runs come from a Lark chat (the frame's
# LARK_MISSION_ID points at one of these). The harness flag
# notifications.lark_failure_notice must also be on for the mission.
LARK_MISSION_IDS = frozenset({LARK_MISSION_ID, "agent_manager_crm_mission"})
_FAILURE_TEXT = "Bot gặp lỗi khi xử lý tin của bạn, vui lòng thử lại sau."


def notify_lark_execution_failed(
    *,
    mission_id: str,
    execution_input: dict,
    status: str,
    lark_failure_notice: bool = False,
) -> None:
    """Send one short error message when a Lark run FAILED. Never raises."""
    try:
        if (
            status != "FAILED"
            or not lark_failure_notice
            or mission_id not in LARK_MISSION_IDS
        ):
            return
        # An active round is system-initiated (beat / worker chain), not
        # a message the user is waiting on. Its chat_id is only context,
        # so a failed round must never post "lỗi khi xử lý tin của bạn"
        # into the user's chat (once per failed round, up to the
        # per-cycle cap). Rounds are tracked on the runtime itself.
        from runtime.mission_runtime import ROUND_MODE

        if (execution_input or {}).get("mode") == ROUND_MODE:
            return
        chat_id = (execution_input or {}).get("chat_id")
        if not isinstance(chat_id, str) or not chat_id:
            return
        from runtime.integrations import lark_client

        # Reply to the asker's own message (reply_in_thread keeps it in
        # the thread that message lives in, or opens one); the thread
        # root is only a fallback for inputs that carry no message_id.
        root_id = (execution_input or {}).get("root_id")
        message_id = (execution_input or {}).get("message_id")
        target = message_id if isinstance(message_id, str) and message_id else None
        if target is None and isinstance(root_id, str) and root_id:
            target = root_id
        if target is not None:
            result = lark_client.reply_message(
                message_id=target, text=_FAILURE_TEXT, reply_in_thread=True
            )
        else:
            result = lark_client.send_message(
                receive_id=chat_id, receive_id_type="chat_id", text=_FAILURE_TEXT
            )
        if isinstance(result, dict) and "error" in result:
            logger.warning(
                "Lark failure notice failed for chat %s: %s", chat_id, result["error"]
            )
    except Exception as exc:  # noqa: BLE001 — notify never blocks
        logger.warning("Lark failure notice raised: %s", exc)
