"""Routing for the Lark frame (agent_lark_me, Step 2).

Pure logic — no I/O, no Lark SDK, no platform calls — so both
transports (webhook + WS channel) share exactly one routing layer.
Transport-specific code normalizes its event into a
``NormalizedMessage`` and calls :func:`route_message`.

Rules, in order (a rule that fails means "no enqueue"):
1. Only text messages are routed (cards, files, ... are dropped).
2. The bot's own messages are skipped (sender_type == "app").
3. Group/topic messages route only when the bot is @-mentioned
   (mentions carry the bot's open_id). DMs route directly. This
   check runs BEFORE the allowlist and the rate limit, so chatter
   that never calls the bot costs nobody a refusal or rate budget
   (P1-3). A card action (``via_card_action=True``) skips it — a
   button press on the bot's own card addresses the bot by itself.
4. Only allowlisted senders route (D-LARK-06) — outsiders get one
   refusal from the frame (rate-limited to 1/hour/user) and no run.
5. Per-sender rate limit (D-LARK-17): 10 messages/minute/open_id.
   The first drop in a window gets one "too fast" notice; the rest
   are silent.
6. ``session_id`` is per (chat, user): ``"lark-" +
   sha1(chat_id + "|" + open_id)[:16]`` (21 chars, fits the platform's
   64-char session pattern; deterministic, so the frame recomputes it
   every time — no mapping table).

Dedupe is NOT here: the caller checks the seen-set BEFORE routing
(a duplicate must not consume rate-limit budget) and marks it ONLY
after a successful enqueue (D-LARK-19) — so a platform failure lets
Lark retry the event instead of losing the message.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field

# Routing decisions (D-LARK-06/17).
RATE_LIMIT_PER_MINUTE = 10
REFUSAL_PER_HOUR = 1
RATE_NOTICE_PER_WINDOW = 1
PLATFORM_DOWN_NOTICE_PER_5MIN = 1

REFUSAL_TEXT = (
    "Xin lỗi, bot này chỉ trả lời người trong danh sách cho phép. Liên hệ admin để được thêm vào."
)
RATE_LIMIT_TEXT = "Bạn nhắn quá nhanh, thử lại sau ít phút."
PLATFORM_DOWN_TEXT = "Hệ thống đang bận, thử lại sau ít phút."
ROUTER_ERROR_TEXT = "Tôi gặp lỗi khi xử lý tin này, bạn thử lại sau nhé."
# Phase 3 (F6): a card action whose mission runtime cannot be
# determined (no mission configured for the card) is refused instead
# of enqueued — the user is told to describe the work instead.
MISSION_UNDETERMINED_TEXT = (
    "Tôi chưa rõ việc này thuộc phần nào nên chưa xử lý được — "
    "bạn mô tả lại việc bạn cần làm giúp tôi nhé."
)
# Phase 6 (final, F6 hardening): a card action whose session is bound
# to a DIFFERENT mission than the card's own mission is refused —
# the card belongs to one mission's runtime, the chat is working under
# another's, and running it under the wrong mission would act on the
# wrong runtime's todos. {bound_mission} names the mission the chat
# is currently bound to, so the user can confirm the switch.
CARD_MISSION_MISMATCH_TEXT = (
    "Thẻ này thuộc phần việc {card_mission}, nhưng chat này đang làm "
    "việc dưới phần {bound_mission} nên tôi chưa xử lý được — bạn "
    "xác nhận muốn chuyển sang phần {card_mission} rồi bấm lại nhé."
)
# Phase 6 (final, F6 hardening): a card action the bot does not know
# (not resolve/assign/escalate/todo_approve/todo_reject) is refused
# instead of enqueued as a generic run — an unknown action carries no
# instruction the agent can act on.
CARD_UNKNOWN_ACTION_TEXT = (
    "Tôi chưa rõ nút này làm gì nên chưa xử lý được — bạn mô tả lại "
    "việc bạn cần làm giúp tôi nhé."
)
# Phase 6 (final, F6 hardening): a todo approve/reject tap that names
# no approval id carries no decision to apply — refused, no execution.
CARD_APPROVAL_MISSING_TEXT = (
    "Tôi chưa rõ bạn duyệt việc nào nên chưa xử lý được — bạn bấm lại "
    "nút trên thẻ phê duyệt nhé."
)


@dataclass
class NormalizedMessage:
    """One inbound Lark message, transport-neutral."""

    message_id: str
    root_id: str | None
    chat_id: str
    chat_type: str  # "p2p" | "group" | "topic"
    sender_type: str  # "user" | "app"
    sender_id: dict  # {union_id, user_id, open_id}
    text: str
    mentions: list = field(default_factory=list)  # open_ids mentioned
    msg_type: str = "text"
    # Thread fields straight from the Lark event (None when absent):
    # root_id is the thread's first message, parent_id the message
    # this one replies to, thread_id the topic/thread id (omt_...).
    parent_id: str | None = None
    thread_id: str | None = None


@dataclass
class RouteDecision:
    action: str  # "route" | "drop" | "refuse" | "rate_limited"
    reason: str
    session_id: str | None = None
    message: NormalizedMessage | None = None


def session_id_for(chat_id: str, open_id: str) -> str:
    """Per-(chat, user) session id (D-LARK-11)."""
    digest = hashlib.sha1(f"{chat_id}|{open_id}".encode("utf-8")).hexdigest()
    return f"lark-{digest[:16]}"


class RateLimiter:
    """Fixed-window per-sender limits, thread-safe (D-LARK-17).

    Three counters share one lock: message rate (10/min), refusal
    rate (1/hour) and rate-limit notices (1/window). Windows are
    fixed (aligned to the clock) — simple and good enough for a
    pre-enqueue guard; the platform's Redis limits stay the second
    line of defence.
    """

    def __init__(
        self,
        per_minute: int = RATE_LIMIT_PER_MINUTE,
        refusal_per_hour: int = REFUSAL_PER_HOUR,
    ):
        self.per_minute = per_minute
        self.refusal_per_hour = refusal_per_hour
        self._lock = threading.Lock()
        self._msg_windows: dict[str, list] = {}  # open_id -> [window, count]
        self._refusal_windows: dict[str, list] = {}
        self._notice_windows: dict[str, list] = {}

    def _check(self, table: dict, key: str, window_seconds: int, limit: int) -> bool:
        now = int(time.time())
        window = now // window_seconds
        with self._lock:
            entry = table.get(key)
            if entry is None or entry[0] != window:
                table[key] = [window, 1]
                return True
            if entry[1] >= limit:
                return False
            entry[1] += 1
            return True

    def allow_sender(self, open_id: str) -> bool:
        """True when this sender may send one more message this minute."""
        return self._check(self._msg_windows, open_id, 60, self.per_minute)

    def allow_refusal(self, open_id: str) -> bool:
        """True when a refusal may be sent to this sender this hour."""
        return self._check(self._refusal_windows, open_id, 3600, self.refusal_per_hour)

    def allow_rate_notice(self, open_id: str) -> bool:
        """True only for the first rate-limited drop in this minute."""
        return self._check(self._notice_windows, open_id, 60, RATE_NOTICE_PER_WINDOW)

    def allow_platform_down_notice(self, open_id: str) -> bool:
        """True only for the first platform-down notice in 5 minutes."""
        return self._check(
            self._notice_windows,
            f"down:{open_id}",
            300,
            PLATFORM_DOWN_NOTICE_PER_5MIN,
        )


def _broker_url(redis_url: str | None, broker_redis_url: str | None) -> str | None:
    """The Redis the API broker uses (DB 0) for the router marker.

    The router's dedupe marker (``router:exec:{message_id}``) lives in
    the API broker (``CELERY_BROKER_URL``, DB 0); the frame's own seen
    set lives in ``REDIS_URL`` (DB 2). The two must not be mixed: the
    frame checks the marker in the broker DB. When no explicit broker
    URL is given, derive DB 0 from REDIS_URL (same server).
    """
    if broker_redis_url:
        return broker_redis_url
    if not redis_url:
        return None
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(redis_url)
    if parsed.path in ("", "/"):
        # No DB in the URL — the default Redis DB is 0, already the broker.
        return redis_url
    return urlunparse(parsed._replace(path="/0"))


class SeenSet:
    """Dedupe by message_id (D-LARK-19).

    Redis when reachable (``REDIS_URL`` — the same Redis the platform
    uses), in-memory fallback otherwise. Redis is the durable path:
    a frame restart must not re-enqueue messages Lark already saw
    answered. The in-memory fallback logs a warning and accepts the
    restart risk. ``mark`` is called ONLY after a successful enqueue.

    The router's dedupe marker (``router:exec:{message_id}``) lives in
    the API broker (DB 0), not in the frame's DB (DB 2) — see
    ``contains_key``. ``broker_redis_url`` (env ``CELERY_BROKER_URL``)
    is the canonical broker URL; without it, DB 0 is derived from
    ``REDIS_URL`` (same server).
    """

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_seconds: int = 3600,
        broker_redis_url: str | None = None,
    ):
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._memory: dict[str, float] = {}
        self._redis = None
        self._broker = None
        self._redis_error_logged = False
        if redis_url:
            try:
                import redis as redis_lib

                self._redis = redis_lib.Redis.from_url(
                    redis_url, socket_connect_timeout=2, socket_timeout=2
                )
                self._redis.ping()
            except Exception as exc:  # noqa: BLE001 — Redis is optional
                self._redis = None
                import logging

                logging.getLogger(__name__).warning(
                    "SeenSet: Redis unreachable (%s) — in-memory dedupe only", exc
                )
        broker_url = _broker_url(redis_url, broker_redis_url)
        if broker_url and broker_url != redis_url:
            try:
                import redis as redis_lib

                self._broker = redis_lib.Redis.from_url(
                    broker_url, socket_connect_timeout=2, socket_timeout=2
                )
                self._broker.ping()
            except Exception as exc:  # noqa: BLE001 — broker is optional
                self._broker = None
                import logging

                logging.getLogger(__name__).warning(
                    "SeenSet: broker Redis unreachable (%s) — router markers unchecked",
                    exc,
                )
        elif broker_url:
            self._broker = self._redis  # same URL — same client

    def contains(self, key: str) -> bool:
        if self._redis is not None:
            try:
                return bool(self._redis.exists(f"lark:seen:{key}"))
            except Exception:  # noqa: BLE001 — fall through to memory
                if not self._redis_error_logged:
                    self._redis_error_logged = True
                    import logging

                    logging.getLogger(__name__).warning(
                        "SeenSet: Redis read failed — in-memory dedupe only"
                    )
        with self._lock:
            expiry = self._memory.get(key)
            return expiry is not None and expiry > time.time()

    def contains_key(self, key: str) -> bool:
        """Read an arbitrary Redis key (not the ``lark:seen:`` namespace).

        Used by the router fallback (§7.3 of the router design doc):
        before re-enqueueing after a router 5xx/timeout, the frame
        checks ``router:exec:{message_id}`` — present means the router
        already claimed the message. The marker lives in the API broker
        (DB 0), so ``router:`` keys are read from the broker client,
        never from the frame's own DB (DB 2) — checking DB 2 was the
        double-processing bug. False when Redis is unreachable (the
        caller then enqueues as usual).
        """
        client = self._broker if key.startswith("router:") else self._redis
        if client is None:
            return False
        try:
            return bool(client.exists(key))
        except Exception:  # noqa: BLE001 — Redis read failed: treat as absent
            return False

    def get_key(self, key: str):
        """Read an arbitrary Redis key's value (not ``lark:seen:``).

        Phase 6 (final, F6 hardening): the card path reads the
        mission binding (``router:mission-binding:{session_id}``) to
        refuse a card whose session is bound to another mission. Same
        client rule as :meth:`contains_key` (``router:`` keys from the
        broker, DB 0). None when Redis is unreachable or the key is
        absent — the caller treats that as "no binding" (fail-open:
        the binding is advisory, Redis down must not block cards).
        """
        client = self._broker if key.startswith("router:") else self._redis
        if client is None:
            return None
        try:
            return client.get(key)
        except Exception:  # noqa: BLE001 — Redis read failed: no binding
            return None

    def mark(self, key: str) -> None:
        if self._redis is not None:
            try:
                self._redis.set(f"lark:seen:{key}", "1", nx=True, ex=self.ttl_seconds)
                return
            except Exception:  # noqa: BLE001 — fall through to memory
                pass
        with self._lock:
            self._memory[key] = time.time() + self.ttl_seconds
            if len(self._memory) > 10000:
                now = time.time()
                for k in [k for k, v in self._memory.items() if v <= now]:
                    del self._memory[k]


def route_message(
    msg: NormalizedMessage,
    *,
    bot_open_id: str | None,
    allowlist: set[str],
    rate_limiter: RateLimiter,
    via_card_action: bool = False,
) -> RouteDecision:
    """Decide what the frame does with one inbound message.

    ``via_card_action``: the operator pressed a button on the bot's
    own card — that addresses the bot by itself, so the @mention
    check is skipped (the allowlist + rate limit still apply).
    """
    if msg.msg_type != "text":
        return RouteDecision("drop", "not_text", message=msg)
    if msg.sender_type == "app":
        return RouteDecision("drop", "own_message", message=msg)
    open_id = (msg.sender_id or {}).get("open_id") or ""
    if not open_id:
        return RouteDecision("drop", "no_sender_open_id", message=msg)
    if not via_card_action and msg.chat_type in ("group", "topic"):
        if bot_open_id:
            if bot_open_id not in (msg.mentions or []):
                return RouteDecision("drop", "not_mentioned", message=msg)
        elif not msg.mentions:
            # Loose mode (bot open_id unknown — see README): route
            # only when somebody was @-mentioned at all.
            return RouteDecision("drop", "not_mentioned", message=msg)
    if open_id not in allowlist:
        if rate_limiter.allow_refusal(open_id):
            return RouteDecision("refuse", "not_allowlisted", message=msg)
        return RouteDecision("drop", "refusal_rate_limited", message=msg)
    if not rate_limiter.allow_sender(open_id):
        return RouteDecision("rate_limited", "rate_limited", message=msg)
    return RouteDecision(
        "route",
        "ok",
        session_id=session_id_for(msg.chat_id, open_id),
        message=msg,
    )
