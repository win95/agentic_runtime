"""Outbound side of the OpenMausBot bridge: how a bot answer reaches Lark.

Every feature here is behind a FrameConfig flag, default off, so with all
flags off the frame sends exactly what it sent before (plain text), except
that a long answer is split instead of cut at 4000 characters.

- rich replies (LARK_RICH_REPLIES): markdown answers become cards.
- choice buttons (LARK_CRM_BUTTONS): ``[[NUT: …]]`` -> one-tap buttons.
- access request (LARK_ACCESS_REQUEST): ``[[XIN_QUYEN]]`` -> request button.
- friendly errors (LARK_FRIENDLY_ERRORS): runtime failures become one
  Vietnamese line for the user + an alert to LARK_OPS_ALERT_EMAILS.
- typing reaction (LARK_TYPING_REACTION=<emoji>): emoji on the user's
  message while the bot works.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

from services.lark_frame import lark_cards
from services.lark_frame import platform as platform_io

logger = logging.getLogger(__name__)

FRIENDLY_ERROR_TEXT = (
    "Bot đang gặp sự cố kỹ thuật, admin đã được báo. Bạn thử lại sau ít phút nhé."
)
# Runtime failure texts OpenMausBot (or this frame) puts in a run output.
_FAILURE_PATTERNS = (
    re.compile(r"^This run didn't finish", re.IGNORECASE),
    re.compile(r"signed out", re.IGNORECASE),
    re.compile(r"^OpenMausBot không hoàn tất được"),
    re.compile(r"rate limit|overloaded|quota", re.IGNORECASE),
)
OPS_ALERT_INTERVAL_SECONDS = 15 * 60
CARD_CACHE_SIZE = 500


def looks_like_failure(output: str) -> bool:
    """Router call: is this output a runtime failure, not an answer?"""
    head = (output or "").strip()[:300]
    return any(p.search(head) for p in _FAILURE_PATTERNS)


class OpsAlerter:
    """Service call: rate-limited admin alerts (one per kind per 15 min)."""

    def __init__(self) -> None:
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def alert(self, state, kind: str, detail: str) -> bool:
        emails = state.ops_alert_emails() if hasattr(state, "ops_alert_emails") else tuple(state.config.ops_alert_emails or ())
        if not emails:
            return False
        now = time.time()
        with self._lock:
            if now - self._last.get(kind, 0) < OPS_ALERT_INTERVAL_SECONDS:
                return False
            self._last[kind] = now
        app = state.default_app
        text = (
            f"[lark-frame] Sự cố: {kind}\n{detail[:800]}\n"
            "Cảnh báo cùng loại sẽ không lặp lại trong 15 phút."
        )
        sent = False
        for email in emails:
            sent = bool(platform_io.send_text_to_email(app.app_id, app.app_secret, email=email, text=text)) or sent
        state.log_event(decision="ops_alert", kind=kind, sent=sent)
        return sent


class CardCache:
    """Service call: recent sent cards by message_id (to edit after a tap).

    Kept in memory and, when a Redis client is given, in Redis for a week,
    so cards sent by crm-notifier can be edited by the frame after a tap.
    """

    TTL_SECONDS = 7 * 24 * 3600

    def __init__(self, size: int = CARD_CACHE_SIZE, redis_client=None) -> None:
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()
        self._redis = redis_client

    def put(self, message_id: str | None, doc: dict) -> None:
        if not message_id:
            return
        with self._lock:
            self._items[message_id] = doc
            self._items.move_to_end(message_id)
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        if self._redis is not None:
            try:
                self._redis.set(f"lark:card:{message_id}", json.dumps(doc, ensure_ascii=False), ex=self.TTL_SECONDS)
            except Exception:  # noqa: BLE001 — memory copy still serves
                pass

    def get(self, message_id: str) -> dict | None:
        with self._lock:
            hit = self._items.get(message_id)
        if hit is not None or self._redis is None:
            return hit
        try:
            raw = self._redis.get(f"lark:card:{message_id}")
            return json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            return None


@contextmanager
def typing_reaction(state, app, message_id: str):
    """Service call: an emoji on the user's message while the bot works."""
    emoji = (state.config.typing_reaction or "").strip()
    reaction_id = None
    if emoji and message_id:
        try:
            reaction_id = platform_io.add_reaction(
                app.app_id, app.app_secret, message_id=message_id, emoji_type=emoji
            )
        except Exception:  # noqa: BLE001 — cosmetic only
            reaction_id = None
    try:
        yield
    finally:
        if reaction_id:
            try:
                platform_io.delete_reaction(
                    app.app_id, app.app_secret, message_id=message_id, reaction_id=reaction_id
                )
            except Exception:  # noqa: BLE001
                pass


def _choice_buttons(chat_id: str, labels: list[str], bot: str = "", asker: str = "") -> list[tuple[str, dict]]:
    return [
        (label, {"action": "crm_choice", "chat_id": chat_id, "choice": label, "bot": bot, "asker": asker})
        for label in labels
    ]


def deliver_reply(
    state,
    app,
    *,
    chat_id: str,
    message_id: str,
    output: str,
    bot: str = "",
    in_thread: bool = True,
    asker: str = "",
) -> bool:
    """Service call: one bot answer -> Lark (cards or text). True if sent.

    ``asker`` (open_id): the only person whose tap on a choice button counts.
    """
    cfg = state.config
    d = lark_cards.parse_directives(output)
    buttons_on = bool(cfg.crm_buttons) and bool(d.buttons)
    access_on = bool(cfg.access_request) and d.access_request
    footer_buttons: list[tuple[str, dict]] = []
    if buttons_on:
        footer_buttons += _choice_buttons(chat_id, d.buttons, bot, asker)
    if access_on:
        footer_buttons.append(
            (lark_cards.ACCESS_REQUEST_LABEL, {"action": "crm_access_request", "chat_id": chat_id})
        )
    # Whatever the UI cannot show goes back into the text.
    text = d.text
    if d.buttons and not buttons_on:
        text = lark_cards.text_fallback(lark_cards.Directives(text=text, buttons=d.buttons))
    if d.access_request and not access_on:
        text = f"{text}\n\n{lark_cards.ACCESS_REQUEST_FALLBACK}".strip()
    if not cfg.rich_replies:
        text = lark_cards.charts_as_text(text)
    if not text and not footer_buttons:
        return False

    if cfg.rich_replies or footer_buttons:
        footer = [lark_cards.button_row(footer_buttons)] if footer_buttons else None
        if not cfg.rich_replies and not lark_cards.looks_rich(text):
            cards = [lark_cards.card([lark_cards._md_element(text)] + (footer or []))]
        else:
            cards = lark_cards.reply_cards(text, footer=footer)
        sent_any = False
        reply_to = message_id
        for doc in cards:
            mid = platform_io.send_or_reply_card(
                app.app_id, app.app_secret, chat_id=chat_id, card=doc, message_id=reply_to,
                in_thread=in_thread,
            )
            if mid:
                sent_any = True
                state.cards.put(mid, doc)
            else:
                break
        if sent_any:
            return True
        logger.warning("Card reply failed — falling back to text")
    ok = False
    for part in lark_cards.split_text(lark_cards.charts_as_text(text)):
        ok = platform_io.send_or_reply_text(
            app.app_id, app.app_secret, chat_id=chat_id, message_id=message_id, text=part,
            in_thread=in_thread,
        ) or ok
    return ok
