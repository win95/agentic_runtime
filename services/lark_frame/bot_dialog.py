"""Bot-to-bot calls in a Lark group (LARK_BOT_DIALOG=1, experiment).

Both Lark apps of this frame (default = Lark_Assistant, crm = Agent_CRM) may
sit in the same group. Plumbing only:

- a bot calls the other one by ending its answer with
  ``[[HOI_BOT: <nội dung>]]``: the frame posts that as a plain text message
  @-mentioning the other bot (cards do not notify bots);
- a message from the other bot that @-mentions this one is routed like a
  user turn (Lark delivers bot messages only to apps holding
  ``im:message.group_at_msg.include_bot:readonly``), and the answer is sent
  back @-mentioning the caller;
- at most ``max_turns`` bot->bot messages per thread root, so two bots
  cannot call each other forever.

Peer bot open_ids differ per app. They are learned from mentions / bot
senders the frame sees, or pinned with ``LARK_BOT_DIALOG_PEERS`` = JSON
``{"default": "<crm bot as seen by the default app>", "crm": "<default bot
as seen by the crm app>"}``.
"""
from __future__ import annotations

import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

TURNS_TTL_SECONDS = 30 * 60
DEFAULT_MAX_TURNS = 6


class BotDialog:
    """Peer-bot ids + per-thread turn counters, shared by both apps."""

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS, pinned_peers: str = ""):
        self.max_turns = max(1, int(max_turns or DEFAULT_MAX_TURNS))
        self._lock = threading.Lock()
        self._turns: dict[tuple[str, str], tuple[int, float]] = {}
        # app name -> open_id of the OTHER app's bot, in this app's namespace
        self._peer_ids: dict[str, str] = {}
        try:
            for k, v in (json.loads(pinned_peers) if pinned_peers else {}).items():
                if v:
                    self._peer_ids[str(k)] = str(v)
        except (ValueError, AttributeError):
            logger.warning("LARK_BOT_DIALOG_PEERS is not a JSON object; ignored")

    def peer_id(self, app_name: str) -> str:
        with self._lock:
            return self._peer_ids.get(app_name, "")

    def learn(self, app, apps, msg) -> None:
        """Service call: note the other bot's open_id from one event."""
        other = next((a for a in apps if a.name != app.name), None)
        if other is None:
            return
        # Only from a person's message that @-mentions the other bot BY NAME
        # (the name comes from bot/v3/info): a bot sender or any bot-flagged
        # mention could be a third-party bot in the group.
        if msg.sender_type == "app" or not other.display_name:
            return
        found = ""
        for open_id in msg.mentions or []:
            if not open_id or open_id == app.bot_open_id:
                continue
            if (msg.mention_names or {}).get(open_id, "").strip() == other.display_name.strip():
                found = open_id
                break
        if not found:
            return
        with self._lock:
            if self._peer_ids.get(app.name) == found:
                return
            self._peer_ids[app.name] = found
        logger.info("bot dialog: app=%s sees the %s bot as %s", app.name, other.name, found)

    def take_turn(self, chat_id: str, root_id: str) -> int | None:
        """Service call: count one bot->bot message; None when over the limit."""
        now = time.time()
        key = (chat_id, root_id)
        with self._lock:
            for k in [k for k, (_, at) in self._turns.items() if now - at > TURNS_TTL_SECONDS]:
                del self._turns[k]
            n = self._turns.get(key, (0, now))[0]
            if n >= self.max_turns:
                return None
            self._turns[key] = (n + 1, now)
            return n + 1

    @staticmethod
    def guidance(app, apps) -> str:
        """One instruction line: how this bot calls the other one."""
        other = next((a for a in apps if a.name != app.name), None)
        if other is None:
            return ""
        who = other.display_name or other.name
        return f"Muốn gọi bot «{who}» trong nhóm này, thêm một dòng cuối [[HOI_BOT: nội dung gửi bot đó]]."

    @staticmethod
    def mention_text(peer_open_id: str, peer_name: str, text: str) -> str:
        """Plain text message that @-mentions a bot."""
        return f'<at user_id="{peer_open_id}">{peer_name}</at> {(text or "").strip()}'.strip()
