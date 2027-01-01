"""Card buttons owned by the frame for Agent_CRM (flags default off).

- ``crm_choice``: a tap on a ``[[NUT: …]]`` button. Only the person the bot
  answered may tap, once per card: the buttons are replaced by "Đã chọn: X"
  and the choice is sent to the bot as that person's next message (webhook
  does the forward).
- ``crm_access_request`` (LARK_ACCESS_REQUEST): a user not in Staff asks
  for access; every LARK_CRM_ADMIN_EMAILS admin gets a card with the
  requester's name/email, "Mở bảng Staff" (LARK_CRM_STAFF_URL, optional),
  "Đã thêm xong" and "Từ chối".
- ``crm_access_grant`` / ``crm_access_deny``: the admin's answer after adding
  the row on Lark Base (no write tool: Staff rows are added by people). The
  frame checks the tapper is a configured admin. On grant it re-reads the
  Staff table (when AWING_BASE_MCP_URL is set): only a person now in Staff
  is told they are in; otherwise the admin is told and the buttons stay.
"""

from __future__ import annotations

import logging

from services.lark_frame import lark_cards
from services.lark_frame import platform as platform_io

logger = logging.getLogger(__name__)

ACCESS_ACTIONS = frozenset({"crm_access_request", "crm_access_grant", "crm_access_deny"})
FRAME_ACTIONS = frozenset({"crm_choice"}) | ACCESS_ACTIONS

CHOICE_NOT_YOURS_NOTE = "Chỉ người đã hỏi mới chọn được. Bạn cần gì thì nhắn bot nhé."
ACCESS_SENT_NOTE = "✅ Đã gửi yêu cầu tới admin CRM. Bạn sẽ nhận tin khi được duyệt."
ACCESS_ALREADY_NOTE = "Yêu cầu của bạn vừa được gửi, admin đang xem."
ACCESS_UNAVAILABLE_NOTE = "Chưa cấu hình admin CRM. Bạn liên hệ quản lý để được thêm vào bảng Staff."
ACCESS_GRANTED_TEXT = (
    "Bạn đã được thêm vào bảng Staff của CRM. Từ giờ bạn dùng được đủ tính năng "
    "của Agent_CRM: xem và đặt lịch hẹn, xem deal của mình."
)
ACCESS_DENIED_TEXT = "Yêu cầu dùng Agent_CRM của bạn chưa được duyệt. Bạn liên hệ quản lý để biết thêm."
ACCESS_NOT_IN_STAFF_NOTE = (
    "⚠️ Chưa thấy **{email}** trong bảng Staff. Cần một dòng Staff đang hoạt động có "
    "đúng Email này (hoặc đúng tài khoản ở cột Nhân viên). Thêm xong bấm lại **Đã thêm xong**."
)


def _patch(state, app, message_id: str, note: str) -> None:
    doc = state.cards.get(message_id)
    if doc is None:
        return
    new = lark_cards.without_buttons(doc, note)
    if platform_io.patch_card(app.app_id, app.app_secret, message_id=message_id, card=new):
        state.cards.put(message_id, new)


def _note_keep_buttons(state, app, message_id: str, note: str) -> None:
    """Service call: put a note above the card's buttons (replacing an older note)."""
    doc = state.cards.get(message_id)
    if doc is None:
        return
    elements = list((doc.get("body") or {}).get("elements") or [])
    elements = [el for el in elements if el.get("element_id") != "staff_note"]
    at = next((i for i, el in enumerate(elements) if el.get("tag") == "column_set"), len(elements))
    elements.insert(at, {**lark_cards._md_element(note), "element_id": "staff_note"})
    new = {**doc, "body": {**(doc.get("body") or {}), "elements": elements}}
    if platform_io.patch_card(app.app_id, app.app_secret, message_id=message_id, card=new):
        state.cards.put(message_id, new)


def claim_choice(state, app, *, card_message_id: str, choice: str) -> bool:
    """Service call: first tap on this card wins; edits the card. -> claimed?"""
    key = state.seen_key(app, f"crm_choice:{card_message_id}")
    if not state.seen.mark_if_absent(key):
        state.log_event(decision="drop", reason="choice_already_made", app=app.name)
        return False
    _patch(state, app, card_message_id, f"**Đã chọn:** {choice}")
    return True


def card_text(state, card_message_id: str, limit: int = 600) -> str:
    """Router call: what the tapped card says, so the bot knows which preview is meant."""
    doc = state.cards.get(card_message_id) or {}
    parts = []
    for el in (doc.get("body") or {}).get("elements") or []:
        if el.get("tag") == "markdown" and el.get("element_id") != "staff_note":
            parts.append(str(el.get("content") or ""))
        elif el.get("tag") == "table":  # a preview's title and time are in its table
            parts += [": ".join(str(v) for v in row.values()) + ";" for row in el.get("rows") or []]
    return " ".join(" ".join(parts).split())[:limit]


def refuse_choice(state, app, *, card_message_id: str) -> None:
    """Service call: someone else tapped; say so once and keep the buttons."""
    state.log_event(decision="drop", reason="choice_not_asker", app=app.name)
    if state.seen.mark_if_absent(state.seen_key(app, f"crm_choice_note:{card_message_id}")):
        _note_keep_buttons(state, app, card_message_id, CHOICE_NOT_YOURS_NOTE)


def _send_card_with_buttons(state, app, email: str, text: str, buttons) -> dict | None:
    """Service call: DM a card, then add buttons that carry its chat_id."""
    first = lark_cards.card([lark_cards._md_element(text)])
    sent = platform_io.send_card_to_email(app.app_id, app.app_secret, email=email, card=first)
    if not sent or not sent.get("message_id"):
        return None
    chat_id = sent.get("chat_id") or ""
    doc = lark_cards.card(
        [lark_cards._md_element(text), lark_cards.button_row(buttons(chat_id))]
    )
    if platform_io.patch_card(app.app_id, app.app_secret, message_id=sent["message_id"], card=doc):
        state.cards.put(sent["message_id"], doc)
    return sent


def handle_access_request(state, app, *, card_message_id: str, open_id: str) -> None:
    """Service call: user taps "Gửi yêu cầu cấp quyền"."""
    admins = state.crm_admins()
    if not admins:
        _patch(state, app, card_message_id, ACCESS_UNAVAILABLE_NOTE)
        return
    profile = state.sender_profile(open_id, app)
    email = str(profile.get("email") or "").lower()
    name = str(profile.get("name") or email or open_id)
    if not email:
        _patch(state, app, card_message_id, "Không đọc được email Lark của bạn: admin cần cấp quyền thủ công.")
        return
    # One request per person per dedupe window (SeenSet TTL, 1 h).
    if not state.seen.mark_if_absent(state.seen_key(app, f"crm_access_req:{email}")):
        _patch(state, app, card_message_id, ACCESS_ALREADY_NOTE)
        return
    text = (
        "**Yêu cầu dùng Agent_CRM**\n"
        f"- Họ tên: {name}\n- Email: {email}\n\n"
        "Người này chưa có trong bảng Staff. Thêm một dòng Staff (Họ tên, Email, "
        "Nhân viên, Dept) trên Lark Base rồi bấm **Đã thêm xong** để báo cho họ."
    )
    staff_url = state.config.crm_staff_url
    sent_any = False
    for admin in admins:
        sent = _send_card_with_buttons(
            state,
            app,
            admin,
            text,
            lambda chat_id: (
                [("Mở bảng Staff", {"url": staff_url})] if staff_url else []
            )
            + [
                ("Đã thêm xong", {"action": "crm_access_grant", "chat_id": chat_id, "email": email, "name": name}),
                ("Từ chối", {"action": "crm_access_deny", "chat_id": chat_id, "email": email, "name": name}),
            ],
        )
        sent_any = sent_any or bool(sent)
    _patch(state, app, card_message_id, ACCESS_SENT_NOTE if sent_any else "Gửi yêu cầu không thành công, bạn thử lại sau.")
    state.log_event(decision="crm_access_requested", app=app.name, sent=sent_any)


def handle_access_answer(state, app, *, action: str, value: dict, card_message_id: str, open_id: str) -> None:
    """Service call: an admin taps grant / deny on a request card."""
    admins = set(state.crm_admins())
    admin_email = str(state.sender_profile(open_id, app).get("email") or "").lower()
    if admin_email not in admins:
        state.log_event(decision="crm_access_not_admin", app=app.name)
        return
    email = str(value.get("email") or "").lower()
    name = str(value.get("name") or "")
    if not email:
        return
    if not state.seen.mark_if_absent(state.seen_key(app, f"crm_access_answer:{card_message_id}")):
        return
    if action == "crm_access_deny":
        _patch(state, app, card_message_id, f"❌ Đã từ chối yêu cầu của {name or email}.")
        platform_io.send_text_to_email(app.app_id, app.app_secret, email=email, text=ACCESS_DENIED_TEXT)
        state.log_event(decision="crm_access_denied", app=app.name)
        return
    # Pull Staff into user-service now, then ask it (not the cached answer).
    staff, authz = getattr(state, "staff", None), getattr(state, "crm_authz", None)
    if staff is not None and authz is not None and staff.sync_now() and authz.in_staff(email=email, fresh=True) is False:
        # Not in Staff yet: tell the admin, keep the buttons, allow a re-tap.
        state.seen.unmark(state.seen_key(app, f"crm_access_answer:{card_message_id}"))
        _note_keep_buttons(state, app, card_message_id, ACCESS_NOT_IN_STAFF_NOTE.format(email=email))
        state.log_event(decision="crm_access_not_in_staff", app=app.name)
        return
    _patch(state, app, card_message_id, f"✅ Đã báo {name or email} là đã được thêm vào Staff.")
    platform_io.send_text_to_email(app.app_id, app.app_secret, email=email, text=ACCESS_GRANTED_TEXT)
    state.log_event(decision="crm_access_granted", app=app.name)
