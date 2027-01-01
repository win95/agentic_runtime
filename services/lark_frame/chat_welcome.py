"""First contact and message types beyond plain text, for runtime bots.

Applies to a Lark app whose default bot runs on the agent runtime
(LARK_RUNTIME_BOTS); the CRM app keeps its own behaviour.

- LARK_WELCOME=1: a greeting when someone opens an empty 1-1 chat (event
  ``im.chat.access_event.bot_p2p_chat_entered_v1``) and when the bot joins a
  group (``im.chat.member.bot.added_v1``). WebSocket transport only.
- LARK_FOLLOW_UPS=1: up to three tappable suggestions under a 1-1 answer
  (Lark "follow-up bubbles"); a tap sends the text as the user's message.
- Always: a rich-text ("post") message is read as text plus its pictures, and
  a type the bot cannot read gets a short notice instead of silence.
"""

from __future__ import annotations

import logging

from services.lark_frame import platform as platform_io

logger = logging.getLogger(__name__)

MAX_POST_IMAGES = 3
WELCOME_TEXT = (
    "Chào bạn, mình là {bot}. Mình giúp được:\n"
    "• Hỏi đáp, soạn, sửa, dịch, tóm tắt văn bản\n"
    "• Đọc file, ảnh bạn gửi vào đây; xuất Excel; làm báo cáo để cùng sửa\n"
    "• Tóm tắt ghi chú cuộc họp, tin nhắn nhóm; xem Lark Task\n"
    "Cứ nhắn như nói chuyện bình thường. Gõ «bắt đầu lại» để xoá ngữ cảnh cũ."
)
WELCOME_FOLLOW_UPS = [
    "Bạn làm được gì?",
    "Tóm tắt giúp mình ghi chú cuộc họp",
    "Thư mục file của mình ở đâu?",
]
# Added to a turn whose answer may carry bubbles.
FOLLOW_UP_GUIDANCE = (
    "Nếu câu trả lời có bước tiếp theo tự nhiên, thêm một dòng cuối "
    "[[GOI_Y: câu 1 | câu 2 | câu 3]]: tối đa 3 câu, mỗi câu dưới 40 ký tự, viết "
    "như lời người dùng nhắn bạn (ví dụ: Xuất bảng này ra Excel), chỉ gồm việc bạn "
    "làm được. Không thêm khi từ chối, hỏi lại, trả lời xã giao hoặc đã có [[NUT: …]]."
)
GROUP_WELCOME_TEXT = (
    "Chào cả nhà, mình là {bot}. Cần gì cứ @{bot} rồi nhắn, ví dụ "
    "«@{bot} tóm tắt tin nhắn hôm nay». Mình chỉ trả lời khi được nhắc tên."
)
# Types that get a notice in a 1-1 chat. Stickers and system messages do not:
# they are rarely a question.
_UNREAD_TYPES = {
    "audio": "tin thoại",
    "media": "video",
    "file": "file",
    "image": "ảnh",
    "merge_forward": "tin chuyển tiếp gộp",
    "share_chat": "danh thiếp nhóm",
    "share_user": "danh thiếp",
    "interactive": "thẻ",
    "location": "vị trí",
}
UNREAD_TEXT = "Mình chưa đọc được {kind}. Bạn nhắn nội dung bằng chữ giúp mình nhé."


def on_runtime(state, app) -> bool:
    """Router call: is this app's default bot answered by the agent runtime?"""
    cfg = state.config
    default_bot = str((cfg.openmausbot_routes or {}).get("default") or "")
    return not app.fixed_bot and default_bot in cfg.runtime_bots


def _bot_name(state, app) -> str:
    return app.display_name or str((state.config.openmausbot_routes or {}).get("default") or "bot")


def post_content(content: dict) -> tuple[str, list[str]]:
    """(text, image keys) of a received rich-text message."""
    if "content" not in content and "content_v2" not in content:  # locale wrapper
        content = next((v for v in content.values() if isinstance(v, dict)), {})
    lines = [str(content.get("title") or "")]
    images: list[str] = []
    for row in content.get("content") or content.get("content_v2") or []:
        out = []
        for el in row if isinstance(row, list) else []:
            if not isinstance(el, dict):
                continue
            tag = el.get("tag")
            if tag in ("text", "md"):
                out.append(str(el.get("text") or ""))
            elif tag == "a":
                text, href = str(el.get("text") or ""), str(el.get("href") or "")
                out.append(f"{text} ({href})" if text and href and text != href else text or href)
            elif tag == "at":
                # "@_user_1": the key the event's mention list uses.
                out.append(str(el.get("user_id") or ""))
            elif tag == "code_block":
                out.append(f"\n```{el.get('language') or ''}\n{el.get('text') or ''}\n```\n")
            elif tag == "img" and el.get("image_key"):
                images.append(str(el["image_key"]))
        lines.append("".join(out))
    return "\n".join(line for line in lines if line.strip()).strip(), images[:MAX_POST_IMAGES]


def notice_unread(state, app, msg) -> None:
    """Service call: say once an hour per person and type that it is not read."""
    kind = _UNREAD_TYPES.get(msg.msg_type)
    open_id = (msg.sender_id or {}).get("open_id") or ""
    if not kind or not open_id or msg.sender_type == "app" or msg.chat_type != "p2p":
        return
    if not on_runtime(state, app) or not (app.allow_all or open_id in app.allowlist):
        return
    if not state.rate_limiter.allow_refusal(f"unread:{msg.msg_type}:{state.rate_key(app, open_id)}"):
        return
    platform_io.send_or_reply_text(
        app.app_id, app.app_secret, chat_id=msg.chat_id, message_id=msg.message_id,
        text=UNREAD_TEXT.format(kind=kind),
    )
    state.log_event(event_id=msg.message_id, decision="unread_type", kind=msg.msg_type, app=app.name)


def _send(state, app, chat_id: str, text: str, follow_ups: list[str]) -> bool:
    data = platform_io.send_message(
        app.app_id, app.app_secret, receive_id=chat_id, receive_id_type="chat_id",
        msg_type="text", content={"text": text},
    )
    if data and follow_ups and state.config.follow_ups:
        platform_io.push_follow_ups(
            app.app_id, app.app_secret, message_id=str(data.get("message_id") or ""), texts=follow_ups
        )
    return data is not None


def chat_entered(state, app, *, chat_id: str, open_id: str, last_message_id: str) -> None:
    """Service call: greet someone who opens an empty 1-1 chat."""
    if not state.config.welcome or not chat_id or last_message_id or not on_runtime(state, app):
        return
    if not (app.allow_all or open_id in app.allowlist):
        return
    # Opening the chat twice before the greeting shows up must not send two.
    if not state.seen.mark_if_absent(state.seen_key(app, f"welcome:{chat_id}")):
        return
    ok = _send(state, app, chat_id, WELCOME_TEXT.format(bot=_bot_name(state, app)), WELCOME_FOLLOW_UPS)
    state.log_event(decision="welcome", app=app.name, sent=ok)


def bot_added(state, app, *, chat_id: str) -> None:
    """Service call: introduce the bot to a group it was added to."""
    if not state.config.welcome or not chat_id or not on_runtime(state, app):
        return
    if not state.seen.mark_if_absent(state.seen_key(app, f"group_welcome:{chat_id}")):
        return
    ok = _send(state, app, chat_id, GROUP_WELCOME_TEXT.format(bot=_bot_name(state, app)), [])
    state.log_event(decision="group_welcome", app=app.name, chat_id=chat_id, sent=ok)
