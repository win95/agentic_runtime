"""Routing for the Lark frame (Step 2)."""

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
USER_QUEUE_WAIT_TEXT = (
    "Mình đang trả lời câu trước của bạn, câu này sẽ được xử lý ngay sau đó."
)
USER_QUEUE_FULL_TEXT = (
    "Bạn đang có nhiều câu chưa xong, đợi bot trả lời rồi hỏi tiếp nhé."
)
BOT_QUEUE_WAIT_TEXT = (
    "Bot đang bận, câu của bạn đang đứng thứ {position}, mình sẽ trả lời ngay khi tới lượt."
)
BOT_QUEUE_FULL_TEXT = "Hệ thống đang quá tải, bạn thử lại sau ít phút nhé."
BOT_QUEUE_TIMEOUT_TEXT = (
    "Bot đang quá bận nên câu này chưa được xử lý, bạn gửi lại giúp mình nhé."
)
USER_QUEUE_TIMEOUT_TEXT = (
    "Câu trước của bạn chạy lâu quá nên câu này chưa được xử lý, bạn gửi lại giúp mình nhé."
)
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
    # Text forms of the message's mentions as they can appear in `text`:
    # the placeholder key ("@_user_1") and "@<display name>" (names may
    # contain spaces, e.g. "@AAMP CLI").
    mention_tokens: list = field(default_factory=list)
    # token -> open_id of the mentioned user/bot, to strip only the bot's own.
    mention_owner: dict = field(default_factory=dict)
    # File / image sent in the chat: {"kind": "file"|"image", "key", "name"}.
    attachment: dict = field(default_factory=dict)
    # open_id -> display name of each mention; open_ids Lark flags as bots.
    mention_names: dict = field(default_factory=dict)
    mention_bots: list = field(default_factory=list)
    images: list = field(default_factory=list)  # image keys inside a "post"


@dataclass
class RouteDecision:
    action: str  # "route" | "drop" | "refuse" | "rate_limited"
    reason: str
    session_id: str | None = None
    message: NormalizedMessage | None = None


# The frame's default mission: none. Set env LARK_MISSION_ID to the
# mission the platform path enqueues (OpenMausBot forwarding needs none).
# An empty default keeps session ids unchanged: the default mission is
# left out of the session hash (see session_id_for).
DEFAULT_LARK_MISSION_ID = ""


def session_id_for(
    chat_id: str,
    open_id: str,
    mission_id: str | None = None,
    namespace: str = "",
) -> str:
    """Per-(chat, user[, mission]) session id (D-LARK-11)."""
    # The default mission keeps the original hash so its existing
    # sessions (history, bindings) stay the same. Any other mission
    # gets its own session per chat/user: a session is bound to one
    # mission + agent (session_service.check_session_binding_async),
    # so reusing the old id under a new mission would be refused.
    # A namespace (second Lark app) likewise gets its own sessions:
    # chat/open ids already differ per app, this makes it explicit.
    if mission_id in (None, "", DEFAULT_LARK_MISSION_ID):
        key = f"{chat_id}|{open_id}"
    else:
        key = f"{mission_id}|{chat_id}|{open_id}"
    if namespace:
        key = f"{namespace}|{key}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return f"lark-{digest[:16]}"


class RateLimiter:
    """Fixed-window per-sender limits, thread-safe (D-LARK-17)."""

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


class UserTurnGate:
    """Per-key FIFO gate: at most ``max_inflight`` turns run, ``max_queued`` wait.

    A key is one user on one bot. ``admit`` says whether a turn runs now,
    must wait (it gets a place in line) or is refused because the line is
    full; ``wait`` blocks until that place is served or the timeout passes;
    ``release`` frees the slot of a finished turn. ``max_inflight <= 0``
    turns the gate off.
    """

    RUN = "run"
    WAIT = "wait"
    FULL = "full"

    def __init__(self, max_inflight: int = 1, max_queued: int = 3) -> None:
        self.max_inflight = max_inflight
        self.max_queued = max(0, max_queued)
        self._cond = threading.Condition()
        self._keys: dict[str, dict] = {}  # key -> {"running": n, "line": [tokens]}

    @property
    def enabled(self) -> bool:
        return self.max_inflight > 0

    def admit(self, key: str) -> tuple[str, object | None]:
        """(RUN, None) | (WAIT, place) | (FULL, None)."""
        with self._cond:
            entry = self._keys.setdefault(key, {"running": 0, "line": []})
            if entry["running"] < self.max_inflight and not entry["line"]:
                entry["running"] += 1
                return self.RUN, None
            if len(entry["line"]) >= self.max_queued:
                self._forget_if_idle(key)
                return self.FULL, None
            place = object()
            entry["line"].append(place)
            return self.WAIT, place

    def wait(self, key: str, place: object, timeout: float) -> bool:
        """Block until ``place`` may run (True) or ``timeout`` passes (False)."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            entry = self._keys[key]
            while not (entry["line"][0] is place and entry["running"] < self.max_inflight):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    entry["line"].remove(place)
                    self._forget_if_idle(key)
                    self._cond.notify_all()
                    return False
                self._cond.wait(remaining)
            entry["line"].pop(0)
            entry["running"] += 1
            return True

    def position(self, key: str, place: object) -> int:
        """1-based place in line (0 when no longer waiting)."""
        with self._cond:
            line = (self._keys.get(key) or {}).get("line") or []
            for index, item in enumerate(line):
                if item is place:
                    return index + 1
            return 0

    def set_limit(self, max_inflight: int) -> None:
        """Change how many may run at once; waiting turns re-check at once."""
        with self._cond:
            self.max_inflight = max_inflight
            self._cond.notify_all()

    def snapshot(self) -> dict[str, dict[str, int]]:
        """{key: {"running": n, "waiting": n}} for health output."""
        with self._cond:
            return {
                key: {"running": entry["running"], "waiting": len(entry["line"])}
                for key, entry in self._keys.items()
            }

    def release(self, key: str) -> None:
        with self._cond:
            entry = self._keys.get(key)
            if entry is None:
                return
            entry["running"] = max(0, entry["running"] - 1)
            self._forget_if_idle(key)
            self._cond.notify_all()

    def _forget_if_idle(self, key: str) -> None:
        entry = self._keys.get(key)
        if entry is not None and not entry["running"] and not entry["line"]:
            del self._keys[key]


def _broker_url(redis_url: str | None, broker_redis_url: str | None) -> str | None:
    """The Redis the API broker uses (DB 0) for the router marker."""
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
    """Dedupe by message_id (D-LARK-19)."""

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
        """Read an arbitrary Redis key (not the ``lark:seen:`` namespace)."""
        client = self._broker if key.startswith("router:") else self._redis
        if client is None:
            return False
        try:
            return bool(client.exists(key))
        except Exception:  # noqa: BLE001 — Redis read failed: treat as absent
            return False

    def get_key(self, key: str):
        """Read an arbitrary Redis key's value (not ``lark:seen:``)."""
        client = self._broker if key.startswith("router:") else self._redis
        if client is None:
            return None
        try:
            return client.get(key)
        except Exception:  # noqa: BLE001 — Redis read failed: no binding
            return None

    def mark_if_absent(self, key: str) -> bool:
        """Service call: atomic dedupe mark; False when already present."""
        if self._redis is not None:
            try:
                return bool(
                    self._redis.set(
                        f"lark:seen:{key}", "1", nx=True, ex=self.ttl_seconds
                    )
                )
            except Exception:  # noqa: BLE001 — fall through to memory
                pass
        with self._lock:
            expiry = self._memory.get(key)
            if expiry is not None and expiry > time.time():
                return False
            self._memory[key] = time.time() + self.ttl_seconds
            return True

    def unmark(self, key: str) -> None:
        """Service call: forget one mark (a failed action may be retried)."""
        if self._redis is not None:
            try:
                self._redis.delete(f"lark:seen:{key}")
            except Exception:  # noqa: BLE001 — memory below still cleared
                pass
        with self._lock:
            self._memory.pop(key, None)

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
    mission_id: str | None = None,
    allow_all: bool = False,
    namespace: str = "",
    allow_files: bool = False,
    accept_bots: bool = False,
    allow_post: bool = False,
) -> RouteDecision:
    """Decide what the frame does with one inbound message."""
    # Files / images only in 1-1 chats (they cannot @-mention the bot) and
    # only where the app accepts them (LARK_FILE_INTAKE, CRM bot).
    is_file = (
        allow_files
        and msg.msg_type in ("file", "image")
        and bool(msg.attachment)
        and msg.chat_type == "p2p"
    )
    is_post = allow_post and msg.msg_type == "post" and bool(msg.text or msg.images)
    if msg.msg_type != "text" and not is_file and not is_post:
        return RouteDecision("drop", "not_text", message=msg)
    if msg.sender_type == "app":
        # LARK_BOT_DIALOG: another bot @-mentioning this one in a group is a
        # dialog turn (the caller checks it belongs to a human's chain).
        if not (
            accept_bots
            and msg.chat_type in ("group", "topic")
            and bot_open_id
            and bot_open_id in (msg.mentions or [])
            and (msg.sender_id or {}).get("open_id") != bot_open_id
        ):
            return RouteDecision("drop", "own_message", message=msg)
        return RouteDecision(
            "route",
            "peer_bot",
            session_id=session_id_for(
                msg.chat_id, f"dialog:{msg.root_id or msg.message_id}", mission_id, namespace
            ),
            message=msg,
        )
    open_id = (msg.sender_id or {}).get("open_id") or ""
    if not open_id:
        return RouteDecision("drop", "no_sender_open_id", message=msg)
    # Rate-limit keys are namespaced per Lark app (open_id already
    # differs per app; the prefix keeps the two apps fully separate).
    rate_key = f"{namespace}:{open_id}" if namespace else open_id
    if not via_card_action and msg.chat_type in ("group", "topic"):
        if bot_open_id:
            if bot_open_id not in (msg.mentions or []):
                return RouteDecision("drop", "not_mentioned", message=msg)
        elif not msg.mentions:
            # Loose mode (bot open_id unknown — see README): route
            # only when somebody was @-mentioned at all.
            return RouteDecision("drop", "not_mentioned", message=msg)
    if not allow_all and open_id not in allowlist:
        if rate_limiter.allow_refusal(rate_key):
            return RouteDecision("refuse", "not_allowlisted", message=msg)
        return RouteDecision("drop", "refusal_rate_limited", message=msg)
    if not rate_limiter.allow_sender(rate_key):
        return RouteDecision("rate_limited", "rate_limited", message=msg)
    return RouteDecision(
        "route",
        "ok",
        session_id=session_id_for(msg.chat_id, open_id, mission_id, namespace),
        message=msg,
    )
