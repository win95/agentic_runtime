"""Webhook frame for agent_lark_me (Step 2, D-LARK-04/19)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from services.lark_frame import openmausbot as omb_io
from services.lark_frame import platform as platform_io
from services.lark_frame.mausbot_context import (
    CRM_BOT_NAMES,
    HistoryStore,
    IdentityResolver,
    identity_block,
)
from services.lark_frame.routing import (
    CARD_APPROVAL_MISSING_TEXT,
    CARD_MISSION_MISMATCH_TEXT,
    CARD_UNKNOWN_ACTION_TEXT,
    DEFAULT_LARK_MISSION_ID,
    MISSION_UNDETERMINED_TEXT,
    PLATFORM_DOWN_TEXT,
    RATE_LIMIT_TEXT,
    REFUSAL_TEXT,
    ROUTER_ERROR_TEXT,
    NormalizedMessage,
    RateLimiter,
    RouteDecision,
    SeenSet,
    route_message,
    session_id_for,
)

logger = logging.getLogger(__name__)

# One source for the default mission: routing.DEFAULT_LARK_MISSION_ID
# (env LARK_MISSION_ID overrides it in __main__.load_config).
MISSION_ID = DEFAULT_LARK_MISSION_ID

OPENMAUSBOT_DOWN_TEXT = (
    "OpenMausBot chưa trả lời được lúc này, bạn thử lại sau ít phút."
)
CRM_GATE_REFUSAL_TEXT = (
    "Bạn chưa có quyền dùng Agent_CRM. Liên hệ admin để được cấp "
    "tài khoản rồi thử lại nhé."
)
CRM_PREFIX_GUIDANCE_TEXT = (
    "Bạn gõ /crm kèm nội dung cần tra cứu CRM nhé, "
    "ví dụ: /crm báo cáo pipeline."
)
CRM_APP_GUIDANCE_TEXT = (
    "Bạn nhắn nội dung cần tra cứu CRM nhé, "
    "ví dụ: báo cáo pipeline tuần này."
)
HISTORY_RESET_TEXT = "Đã xóa lịch sử hội thoại với {bot}. Bạn bắt đầu lại nhé."
ASSISTANT_CRM_GUIDANCE = (
    "Nếu yêu cầu liên quan CRM (khách hàng, deal, pipeline, báo cáo "
    "bán hàng), hãy hướng dẫn người dùng gõ /crm kèm nội dung để "
    "chuyển sang Agent_CRM."
)
ASSISTANT_CRM_APP_GUIDANCE = (
    "Nếu yêu cầu liên quan CRM (khách hàng, deal, pipeline, báo cáo "
    "bán hàng), hãy hướng dẫn người dùng nhắn cho bot Agent_CRM "
    "trong danh sách chat Lark (hoặc gõ /crm kèm nội dung ở đây) "
    "để Agent_CRM xử lý."
)
CRM_FILE_LINK_GUIDANCE = (
    "Khi tạo file cho người dùng, hãy ghi file vào thư mục "
    "/home/node/output/, gọi tool upload_file_for_download với tên "
    "file đó, rồi đưa link tải trả về vào câu trả lời và nói rõ "
    "link hết hạn sau 24 giờ."
)
RESET_KEYWORDS = frozenset({"bắt đầu lại", "/reset"})

# Phase 6 (final, F6 hardening): the only card actions the bot knows.
# Anything else is refused at the card path instead of enqueued as a
# generic run — an unknown action carries no instruction the agent
# can act on, and a button value is attacker-controlled text anyone
# in the group can copy. Incident actions (resolve/assign/escalate)
# come from the alert card (skills/agent-lark/SKILL.md); todo actions
# from the F11 approval card (runtime/integrations/lark_card.py).
CARD_ACTIONS = frozenset(
    {"resolve", "assign", "escalate", "todo_approve", "todo_reject"}
)

# A signed request older than this is a replay, not a live event.
SIGNATURE_MAX_AGE_SECONDS = 300
# Lark event bodies are small JSON; anything larger is not a Lark event.
MAX_CONTENT_LENGTH = 1_000_000


@dataclass
class FrameConfig:
    app_id: str
    app_secret: str
    verification_token: str = ""
    encrypt_key: str = ""
    platform_base_url: str = "http://localhost:8000"
    platform_api_key: str = ""
    allowlist: set = field(default_factory=set)
    # When True, any Lark user (any tenant) may use the bot. The
    # allowlist is ignored; rate limits and @bot checks still apply.
    allow_all: bool = False
    bot_open_id: str | None = None  # None -> fetch at startup via bot/v3/info
    host: str = "0.0.0.0"
    port: int = 8000
    # Health-only server in websocket mode (D-LARK-18): FRAME_PORT
    # defaults to 8000, which the platform already occupies, so the
    # health server needs its own port.
    health_port: int = 8003
    redis_url: str | None = None
    # Redis the API broker uses (env CELERY_BROKER_URL, DB 0) — the
    # router's dedupe marker lives there, not in redis_url (DB 2).
    # None = derive DB 0 from redis_url (same server).
    broker_redis_url: str | None = None
    transport: str = "webhook"
    # Mission to enqueue (env LARK_MISSION_ID; default is the
    # agent_lark_me mission).
    mission_id: str = MISSION_ID
    # OpenMausBot forwarding mode: when the Unix socket is set, routed
    # Lark messages go to the OpenMausBot container instead of the
    # platform's /executions path. The credential file is shared on the
    # same compose volume and holds the /hooks/<id>/<secret> path.
    openmausbot_webhook_socket: str | None = None
    openmausbot_webhook_credential: str = "/run/openmausbot/webhook.json"
    openmausbot_api_base: str = "http://openmausbot:8799"
    openmausbot_api_token: str = "/run/openmausbot/api-token"
    openmausbot_reply_timeout: int = 180
    # Routing rules JSON: default bot + prefix/chat/sender routes.
    openmausbot_routes: dict = field(default_factory=dict)
    # Identity enrichment via user_service (fail-open; empty = skipped).
    user_service_url: str = ""
    user_service_api_key: str = ""
    # Gate flag (env LARK_USER_GATE, default off): when on, verified
    # unknown/disabled users are blocked from the CRM bot only.
    user_gate: bool = False
    # Conversation history: char cap only (no turn cap), sliding TTL.
    history_max_chars: int = 7000
    history_ttl_seconds: int = 86400
    # Second Lark app (env LARK_CRM_APP_ID/SECRET): a dedicated bot in
    # the Lark chat list wired 1:1 to the CRM MausBot bot, so users
    # pick the bot instead of typing /crm. Empty = feature off and
    # the frame behaves exactly as the single-app build.
    crm_app_id: str = ""
    crm_app_secret: str = ""
    crm_bot_name: str = "Agent_CRM"
    # open_ids differ per Lark app, so the CRM app has its own
    # allowlist; allow_all is shared (LARK_ALLOW_ALL covers both).
    crm_allowlist: set = field(default_factory=set)
    crm_bot_open_id: str | None = None
    # Webhook transport only: the CRM app's own verification values.
    crm_verification_token: str = ""
    crm_encrypt_key: str = ""

    @property
    def forward_to_openmausbot(self) -> bool:
        return bool(self.openmausbot_webhook_socket)

    @property
    def crm_app_enabled(self) -> bool:
        return bool(self.crm_app_id and self.crm_app_secret)


@dataclass
class LarkApp:
    """One Lark Custom App served by this frame."""

    name: str  # "default" | "crm" — log/health/dedupe namespace
    app_id: str
    app_secret: str
    # Non-empty: every message/card on this app goes to this MausBot
    # bot (no prefix routing). Empty: LARK_OPENMAUSBOT_ROUTES rules.
    fixed_bot: str = ""
    allowlist: set = field(default_factory=set)
    allow_all: bool = False
    bot_open_id: str | None = None  # fetched at startup when unset
    verification_token: str = ""
    encrypt_key: str = ""
    # WS liveness for /healthz: None = not known yet / webhook mode.
    connected: bool | None = None
    last_event_at: float = 0.0

    @property
    def namespace(self) -> str:
        """Service call: key namespace; default app keeps legacy keys."""
        return "" if self.name == "default" else self.name


# Sender profile (Lark contact API) cache: a success is reused for a day,
# a failure (scope missing, contact range, Lark down) retried hourly.
CONTACT_CACHE_SECONDS = 24 * 3600.0
CONTACT_RETRY_SECONDS = 3600.0


class FrameState:
    """Shared frame state (thread-safe by construction)."""

    def __init__(self, config: FrameConfig):
        self.config = config
        self.rate_limiter = RateLimiter()
        self.seen = SeenSet(config.redis_url, broker_redis_url=config.broker_redis_url)
        self.started_at = time.time()
        self.default_app = LarkApp(
            name="default",
            app_id=config.app_id,
            app_secret=config.app_secret,
            allowlist=config.allowlist,
            allow_all=config.allow_all,
            bot_open_id=config.bot_open_id,
            verification_token=config.verification_token,
            encrypt_key=config.encrypt_key,
        )
        self.crm_app: LarkApp | None = None
        if config.crm_app_enabled:
            self.crm_app = LarkApp(
                name="crm",
                app_id=config.crm_app_id,
                app_secret=config.crm_app_secret,
                fixed_bot=config.crm_bot_name or "Agent_CRM",
                allowlist=config.crm_allowlist,
                allow_all=config.allow_all,
                bot_open_id=config.crm_bot_open_id,
                verification_token=config.crm_verification_token,
                encrypt_key=config.crm_encrypt_key,
            )
            if not config.allow_all and not config.crm_allowlist:
                logger.warning(
                    "CRM Lark app configured but LARK_CRM_ALLOWLIST is "
                    "empty and LARK_ALLOW_ALL is off — every sender on "
                    "the CRM bot will be refused (open_ids differ per "
                    "Lark app, the default allowlist does not apply)"
                )
        self.apps: list[LarkApp] = [self.default_app] + (
            [self.crm_app] if self.crm_app else []
        )
        self.identity = IdentityResolver(
            config.user_service_url, config.user_service_api_key
        )
        self.history = HistoryStore(
            config.redis_url,
            max_chars=config.history_max_chars,
            ttl_seconds=config.history_ttl_seconds,
        )
        # (app name, open_id) -> (expires_at, {"name", "email"} | None)
        self._contacts: dict[tuple[str, str], tuple[float, dict | None]] = {}
        self._contacts_lock = threading.Lock()

    @property
    def bot_open_id(self) -> str | None:
        """Service call: default app's bot open_id (legacy accessor)."""
        return self.default_app.bot_open_id

    @bot_open_id.setter
    def bot_open_id(self, value: str | None) -> None:
        self.default_app.bot_open_id = value

    def seen_key(self, app: LarkApp, key: str) -> str:
        """Service call: dedupe key namespaced per Lark app."""
        return f"{app.namespace}:{key}" if app.namespace else key

    def rate_key(self, app: LarkApp, open_id: str) -> str:
        """Service call: rate-limit key namespaced per Lark app."""
        return f"{app.namespace}:{open_id}" if app.namespace else open_id

    def sender_profile(self, open_id: str, app: LarkApp | None = None) -> dict:
        """The sender's Lark name + email, looked up at most once per"""
        app = app or self.default_app
        if not open_id:
            return {}
        cache_key = (app.name, open_id)
        now = time.time()
        with self._contacts_lock:
            hit = self._contacts.get(cache_key)
            if hit is not None and hit[0] > now:
                return dict(hit[1] or {})
        try:
            contact = platform_io.fetch_lark_contact(
                app.app_id, app.app_secret, open_id=open_id
            )
        except Exception as exc:  # noqa: BLE001 — never break routing
            contact = {"error": str(exc)[:200], "permission": False}
        if "error" in contact:
            if contact.get("permission"):
                logger.warning(
                    "Lark contact lookup refused (code %s): grant the app the "
                    "scopes %s and include the user in the app's contact "
                    "range — the user stays without a name/email",
                    contact.get("code"),
                    " + ".join(platform_io.CONTACT_SCOPES),
                )
            else:
                logger.warning("Lark contact lookup failed: %s", contact.get("error"))
            profile, ttl = None, CONTACT_RETRY_SECONDS
        else:
            profile = {k: v for k, v in contact.items() if v}
            if not profile:
                logger.warning(
                    "Lark contact lookup returned no name/email (fields not "
                    "visible to the app — check %s)",
                    " + ".join(platform_io.CONTACT_SCOPES),
                )
            ttl = CONTACT_CACHE_SECONDS
        with self._contacts_lock:
            self._contacts[cache_key] = (now + ttl, profile)
        return dict(profile or {})

    def log_event(self, **fields) -> None:
        """One structured log line per event (for 'bot im lặng' debug)."""
        logger.info("lark event %s", " ".join(f"{k}={v}" for k, v in fields.items()))

    def ensure_bot_open_id(self, app: LarkApp | None = None) -> None:
        """Learn one app's bot open_id once (for @bot detection)."""
        app = app or self.default_app
        if app.bot_open_id:
            return
        app.bot_open_id = platform_io.fetch_bot_open_id(app.app_id, app.app_secret)
        if app.bot_open_id:
            logger.info("Lark bot open_id resolved (app=%s)", app.name)
        else:
            logger.warning(
                "Lark bot open_id unknown (app=%s) — group routing falls "
                "back to loose mode (any mention routes); set the app's "
                "bot open_id env or check its credentials",
                app.name,
            )

    def ensure_all_bot_open_ids(self) -> None:
        """Service call: resolve every app's bot id; one failure is local."""
        for app in self.apps:
            try:
                self.ensure_bot_open_id(app)
            except Exception as exc:  # noqa: BLE001 — other apps keep serving
                logger.warning(
                    "Lark bot open_id fetch failed (app=%s): %s", app.name, exc
                )


def verify_signature(headers, body: bytes, encrypt_key: str) -> bool:
    """SHA256 request signature (the SDK's exact algorithm) + freshness."""
    if not encrypt_key:
        return None
    timestamp = headers.get("X-Lark-Request-Timestamp") or ""
    nonce = headers.get("X-Lark-Request-Nonce") or ""
    signature = headers.get("X-Lark-Signature") or ""
    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return None
    if abs(time.time() - ts) > SIGNATURE_MAX_AGE_SECONDS:
        return None
    expected = hashlib.sha256((timestamp + nonce + encrypt_key).encode("utf-8") + body).hexdigest()
    return hmac.compare_digest(signature, expected)


def _token_matches(token: str, verification_token: str) -> bool:
    """A verification token matches only when one is configured."""
    if not verification_token:
        return None
    return hmac.compare_digest(token or "", verification_token)


def decrypt_payload(body: dict, encrypt_key: str) -> dict:
    """Decrypt an encrypted event body (``{"encrypt": ...}``)."""
    encrypt = body.get("encrypt")
    if not encrypt:
        return body
    if not encrypt_key:
        raise ValueError("encrypted event but no LARK_ENCRYPT_KEY configured")
    try:
        from Crypto.Cipher import AES
    except ImportError as exc:
        raise ValueError("pycryptodome is not installed") from exc
    key = hashlib.sha256(encrypt_key.encode("utf-8")).digest()
    raw = base64.b64decode(encrypt)
    if len(raw) < AES.block_size * 2 or len(raw) % AES.block_size != 0:
        raise ValueError("invalid ciphertext length")
    cipher = AES.new(key, AES.MODE_CBC, raw[: AES.block_size])
    plain = cipher.decrypt(raw[AES.block_size :])
    pad = plain[-1]
    if pad < 1 or pad > AES.block_size or plain[-pad:] != bytes([pad]) * pad:
        raise ValueError("invalid PKCS7 padding")
    return json.loads(plain[:-pad].decode("utf-8"))


def normalize_message_event(event: dict) -> NormalizedMessage | None:
    """Schema 2.0 ``im.message.receive_v1`` event -> NormalizedMessage."""
    message = event.get("message") or {}
    sender = event.get("sender") or {}
    sender_id = sender.get("sender_id") or {}
    content_raw = message.get("content") or "{}"
    try:
        content = json.loads(content_raw)
    except (json.JSONDecodeError, TypeError):
        content = {}
    text = content.get("text", "") if isinstance(content, dict) else ""
    mentions = []
    for m in message.get("mentions") or []:
        mid = (m or {}).get("id") or {}
        open_id = mid.get("open_id")
        if open_id:
            mentions.append(open_id)
    message_id = message.get("message_id") or ""
    if not message_id or not message.get("chat_id"):
        return None
    return NormalizedMessage(
        message_id=message_id,
        root_id=message.get("root_id") or None,
        chat_id=message.get("chat_id"),
        chat_type=message.get("chat_type") or "",
        sender_type=sender.get("sender_type") or "",
        sender_id={
            "union_id": sender_id.get("union_id") or "",
            "user_id": sender_id.get("user_id") or "",
            "open_id": sender_id.get("open_id") or "",
        },
        text=text,
        mentions=mentions,
        msg_type=message.get("message_type") or "",
        parent_id=message.get("parent_id") or None,
        thread_id=message.get("thread_id") or None,
    )


def _route_via_router(
    state: FrameState,
    msg: NormalizedMessage,
    session_id: str,
    user_id: str | None,
) -> tuple[int | None, dict | None]:
    """Call POST /router/route. Transport failure → (None, None)."""
    cfg = state.config
    message: dict = {
        "text": msg.text,
        "message_id": msg.message_id,
        "chat_id": msg.chat_id,
        "chat_type": msg.chat_type,
    }
    for key in ("root_id", "parent_id", "thread_id"):
        value = getattr(msg, key, None)
        if value:
            message[key] = value
    sender = {k: v for k, v in (msg.sender_id or {}).items() if v}
    try:
        return platform_io.route_via_router(
            cfg.platform_base_url,
            cfg.platform_api_key,
            mission_id=cfg.mission_id,
            channel="lark",
            session_id=session_id,
            user_id=user_id,
            message=message,
            sender=sender,
        )
    except Exception as exc:  # noqa: BLE001 — 5xx/timeout: caller falls back
        state.log_event(event_id=msg.message_id, decision="router_error", error=str(exc)[:200])
        return None, None


def handle_routed_message(
    state: FrameState,
    msg: NormalizedMessage,
    decision: RouteDecision,
    app: LarkApp | None = None,
) -> int:
    """Sync the sender, route via the fast router, fall back to enqueue."""
    cfg = state.config
    app = app or state.default_app
    open_id = (msg.sender_id or {}).get("open_id") or ""
    union_id = (msg.sender_id or {}).get("union_id") or ""
    profile = state.sender_profile(open_id, app)
    try:
        synced = platform_io.sync_user(
            cfg.platform_base_url,
            cfg.platform_api_key,
            open_id=open_id,
            union_id=union_id,
            display_name=profile.get("name") or "",
            contact_email=profile.get("email") or "",
        )
        user_id = synced.get("user_id")
    except platform_io.PlatformError as exc:
        state.log_event(event_id=msg.message_id, decision="platform_error", error=str(exc)[:200])
        if state.rate_limiter.allow_platform_down_notice(state.rate_key(app, open_id)):
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                text=PLATFORM_DOWN_TEXT,
            )
        return 500
    except Exception as exc:  # noqa: BLE001 — the frame must never die here
        state.log_event(event_id=msg.message_id, decision="error", error=str(exc)[:200])
        return 500
    session_id = decision.session_id or session_id_for(
        msg.chat_id, open_id, cfg.mission_id, app.namespace
    )
    status, resp = _route_via_router(state, msg, session_id, user_id)
    if status == 200 and isinstance(resp, dict):
        action = resp.get("action")
        if action == "fast_answer":
            reply = resp.get("reply") or ""
            if not platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                text=reply,
            ):
                # The reply never went out — do NOT mark seen; 500 so
                # Lark retries and the turn is answered again.
                state.log_event(event_id=msg.message_id, decision="reply_failed")
                return 500
            state.seen.mark(state.seen_key(app, msg.message_id))
            state.log_event(
                event_id=msg.message_id,
                decision="routed_fast_answer",
                chat_id=msg.chat_id,
                user_id=user_id,
                session_id=session_id,
            )
            return 200
        if action == "hold":
            state.seen.mark(state.seen_key(app, msg.message_id))
            state.log_event(
                event_id=msg.message_id,
                decision="routed_hold",
                chat_id=msg.chat_id,
                user_id=user_id,
                session_id=session_id,
            )
            return 200
        if action == "execute":
            if resp.get("fallback"):
                state.log_event(
                    event_id=msg.message_id,
                    decision="routed_fallback",
                    error=str(resp.get("fallback"))[:200],
                )
            state.seen.mark(state.seen_key(app, msg.message_id))
            state.log_event(
                event_id=msg.message_id,
                decision="routed",
                chat_id=msg.chat_id,
                user_id=user_id,
                session_id=session_id,
            )
            return 200
        state.log_event(
            event_id=msg.message_id,
            decision="router_unknown_action",
            error=str(action)[:200],
        )
    elif status in (422, 404):
        # Invalid input / mission gone — re-enqueueing fails the same
        # way. One notice, mark seen, 200.
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=ROUTER_ERROR_TEXT,
        )
        state.seen.mark(state.seen_key(app, msg.message_id))
        state.log_event(
            event_id=msg.message_id,
            decision="router_rejected",
            error=str(resp)[:200],
        )
        return 200
    # 5xx / timeout / connection / unknown action: fall back to the
    # direct enqueue path — unless the router already claimed this
    # message (marker §7.3), in which case do not double-enqueue.
    if msg.message_id and state.seen.contains_key(f"router:exec:{msg.message_id}"):
        state.seen.mark(state.seen_key(app, msg.message_id))
        state.log_event(
            event_id=msg.message_id,
            decision="routed_marker",
            chat_id=msg.chat_id,
            user_id=user_id,
            session_id=session_id,
        )
        return 200
    try:
        platform_io.enqueue(
            cfg.platform_base_url,
            cfg.platform_api_key,
            mission_id=cfg.mission_id,
            input_data={
                "message": msg.text,
                "chat_id": msg.chat_id,
                "chat_type": msg.chat_type,
                "sender_id": msg.sender_id,
                "message_id": msg.message_id,
                "root_id": msg.root_id or "",
                **{
                    key: value
                    for key in ("parent_id", "thread_id")
                    if (value := getattr(msg, key, None))
                },
            },
            session_id=session_id,
            user_id=user_id,
        )
    except platform_io.PlatformError as exc:
        state.log_event(event_id=msg.message_id, decision="platform_error", error=str(exc)[:200])
        if state.rate_limiter.allow_platform_down_notice(state.rate_key(app, open_id)):
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                text=PLATFORM_DOWN_TEXT,
            )
        return 500
    except Exception as exc:  # noqa: BLE001 — the frame must never die here
        # A bug in the platform callers (not a platform failure) still
        # means "not enqueued" — 500 so Lark retries, instead of a
        # dropped connection.
        state.log_event(event_id=msg.message_id, decision="error", error=str(exc)[:200])
        return 500
    state.seen.mark(state.seen_key(app, msg.message_id))
    state.log_event(
        event_id=msg.message_id,
        decision="routed",
        chat_id=msg.chat_id,
        user_id=user_id,
        session_id=session_id,
    )
    return 200


def select_openmausbot_bot(
    config: FrameConfig,
    *,
    text: str,
    chat_id: str = "",
    sender_open_id: str = "",
) -> tuple[str, str]:
    """Pick the OpenMausBot bot for one Lark message.

    Rules come from ``LARK_OPENMAUSBOT_ROUTES`` (JSON):
    ``{"default": "Lark_Assistant", "routes": [
       {"prefix": "/crm", "bot": "Agent_CRM", "strip_prefix": true}]}``
    A rule may match on ``prefix`` (message text), ``chat_id`` or
    ``sender`` (Lark open_id). The first matching rule wins; otherwise
    the configured default bot is used. Returns ``(bot, effective_text)``;
    a prefix match with an empty remainder returns ``""`` as the text.
    """
    routes = config.openmausbot_routes or {}
    default = str(routes.get("default") or "")
    effective = text
    stripped = text.strip()
    # Group text may start with a mention token ("@Bot /crm ...");
    # retry prefix matching without it, conservatively one token.
    candidates = [stripped]
    mention = re.match(r"^@\S+\s+(.*)$", stripped, flags=re.DOTALL)
    if mention:
        candidates.append(mention.group(1).strip())
    for rule in routes.get("routes") or []:
        if not isinstance(rule, dict) or not rule.get("bot"):
            continue
        matched = False
        prefix = str(rule.get("prefix") or "")
        if prefix:
            for candidate in candidates:
                if not candidate.lower().startswith(prefix.lower()):
                    continue
                rest = candidate[len(prefix):]
                if rest and not rest[0].isspace():
                    continue  # word boundary: /crmx is not /crm
                matched = True
                if rule.get("strip_prefix"):
                    effective = rest.strip()
                elif candidate is not stripped:
                    effective = candidate
                break
        if not matched and rule.get("chat_id") and str(rule["chat_id"]) == chat_id:
            matched = True
        elif not matched and rule.get("sender") and str(rule["sender"]) == sender_open_id:
            matched = True
        if matched:
            return str(rule["bot"]), effective
    return default, effective


def forward_to_openmausbot(
    state: FrameState,
    *,
    text: str,
    chat_id: str,
    message_id: str,
    event: str,
    payload_extra: dict | None = None,
    bot: str | None = None,
    instruction_extra: str = "",
    app: LarkApp | None = None,
) -> str | None:
    """Service call: one event -> OpenMausBot -> Lark reply; output or None."""
    cfg = state.config
    app = app or state.default_app
    delivery_id = f"lark:{message_id or uuid.uuid4().hex}"
    instruction = (
        "Trả lời ngắn gọn bằng tiếng Việt, chỉ gửi nội dung tin nhắn "
        "cho người dùng Lark, không thêm tiêu đề hay giải thích."
    )
    if instruction_extra:
        instruction = f"{instruction}\n{instruction_extra}"
    payload = {
        "event": event,
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "instruction": instruction,
        "entry_app": app.name,
    }
    if payload_extra:
        # Extra fields never overwrite the core payload keys.
        payload.update(
            {
                k: v
                for k, v in payload_extra.items()
                if k not in ("event", "text", "instruction", "chat_id", "message_id")
            }
        )
    try:
        receipt = omb_io.deliver(
            cfg.openmausbot_webhook_socket or "",
            cfg.openmausbot_webhook_credential,
            payload,
            delivery_id,
            bot=bot,
        )
    except Exception as exc:  # noqa: BLE001 — bridge must not kill the frame
        state.log_event(
            event_id=message_id,
            decision="openmausbot_deliver_error",
            error=str(exc)[:200],
        )
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=OPENMAUSBOT_DOWN_TEXT,
        )
        return None
    run_id = str(receipt.get("runId") or "")
    if not run_id:
        state.log_event(
            event_id=message_id,
            decision="openmausbot_no_run",
            receipt=str(receipt)[:200],
        )
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=OPENMAUSBOT_DOWN_TEXT,
        )
        return None
    state.log_event(
        event_id=message_id,
        decision="openmausbot_run",
        run_id=run_id,
        chat_id=chat_id,
    )
    output = omb_io.wait_for_output(
        cfg.openmausbot_api_base,
        run_id,
        timeout=cfg.openmausbot_reply_timeout,
        token_file=cfg.openmausbot_api_token,
    )
    if not output:
        state.log_event(event_id=message_id, decision="openmausbot_no_output", run_id=run_id)
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=OPENMAUSBOT_DOWN_TEXT,
        )
        return None
    if not platform_io.send_or_reply_text(
        app.app_id,
        app.app_secret,
        chat_id=chat_id,
        message_id=message_id,
        text=output[:4000],
    ):
        state.log_event(
            event_id=message_id,
            decision="openmausbot_reply_failed",
            run_id=run_id,
        )
        return None
    state.log_event(
        event_id=message_id,
        decision="openmausbot_replied",
        run_id=run_id,
        chat_id=chat_id,
    )
    return output[:4000]


def _is_crm_bot(state: FrameState, bot: str) -> bool:
    """Router call: CRM bot by known name or configured CRM bot name."""
    return bot in CRM_BOT_NAMES or bot == state.config.crm_bot_name


def _gate_blocks(state: FrameState, bot: str, outcome: str) -> bool:
    """Router call: gate flag on + CRM bot + verified unknown/disabled."""
    return (
        state.config.user_gate
        and _is_crm_bot(state, bot)
        and outcome in ("unknown", "disabled")
    )


def _assistant_guidance(state: FrameState) -> str:
    """Service call: CRM guidance matching the configured entry points."""
    return ASSISTANT_CRM_APP_GUIDANCE if state.crm_app else ASSISTANT_CRM_GUIDANCE


def _resolve_identity(
    state: FrameState,
    union_id: str,
    open_id: str,
    bot: str,
    event_id: str,
    app: LarkApp | None = None,
):
    """Service call: identity lookup + outcome log; never raises."""
    app = app or state.default_app
    result = state.identity.resolve(union_id, open_id, app_name=app.name)
    state.log_event(
        event_id=event_id,
        decision="identity_lookup",
        outcome=result.outcome,
        bot=bot,
        app=app.name,
        user_id=(result.identity or {}).get("user_id", ""),
    )
    return result


def _fixed_bot_text(text: str) -> str:
    """Router call: text for a fixed-bot app (mention + /crm stripped)."""
    stripped = text.strip()
    mention = re.match(r"^@\S+\s+(.*)$", stripped, flags=re.DOTALL)
    if mention:
        stripped = mention.group(1).strip()
    if stripped.lower().startswith("/crm"):
        rest = stripped[len("/crm"):]
        if not rest or rest[0].isspace():
            return rest.strip()
    return stripped


def _run_message_forward(
    state, msg, bot, effective_text, identity, session_id, app=None
) -> None:
    """Service call: history load -> forward -> store, serialized per session."""
    app = app or state.default_app
    extra = {
        "chat_type": msg.chat_type,
        "sender": {k: v for k, v in (msg.sender_id or {}).items() if v},
        "root_id": msg.root_id or "",
        "parent_id": msg.parent_id or "",
        "thread_id": msg.thread_id or "",
        "message_type": msg.msg_type,
        "target_bot": bot,
    }
    with state.history.lock(bot, session_id):
        blocks = [
            identity_block(identity),
            state.history.load_block(bot, session_id),
        ]
        if not _is_crm_bot(state, bot):
            blocks.append(_assistant_guidance(state))
        else:
            blocks.append(CRM_FILE_LINK_GUIDANCE)
        output = forward_to_openmausbot(
            state,
            text=effective_text,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            event="lark.message.receive_v1",
            payload_extra=extra,
            bot=bot,
            instruction_extra="\n".join(b for b in blocks if b),
            app=app,
        )
        if output:
            state.history.store(
                bot,
                session_id,
                sender=(identity or {}).get("display_name") or "",
                text=effective_text,
                reply=output,
            )


def dispatch_message_to_openmausbot(
    state: FrameState,
    msg: NormalizedMessage,
    decision: RouteDecision,
    app: LarkApp | None = None,
) -> int:
    """Router call: select bot -> identity/gate -> mark seen -> dispatch."""
    cfg = state.config
    app = app or state.default_app
    sender_open_id = str((msg.sender_id or {}).get("open_id") or "")
    union_id = str((msg.sender_id or {}).get("union_id") or "")
    if app.fixed_bot:
        # Dedicated CRM bot: no prefix needed, /crm still stripped.
        bot, effective_text = app.fixed_bot, _fixed_bot_text(msg.text)
    else:
        bot, effective_text = select_openmausbot_bot(
            cfg, text=msg.text, chat_id=msg.chat_id, sender_open_id=sender_open_id
        )
    state.log_event(
        event_id=msg.message_id,
        decision="openmausbot_route",
        bot=bot,
        app=app.name,
        chat_id=msg.chat_id,
    )
    result = _resolve_identity(
        state, union_id, sender_open_id, bot, msg.message_id, app
    )
    if _gate_blocks(state, bot, result.outcome):
        # Not marked seen: after being granted access the same
        # message can be sent again and will pass.
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=CRM_GATE_REFUSAL_TEXT,
        )
        state.log_event(
            event_id=msg.message_id,
            decision="user_blocked",
            reason=result.outcome,
            bot=bot,
            app=app.name,
            chat_id=msg.chat_id,
        )
        return 200
    session_id = decision.session_id or session_id_for(
        msg.chat_id, sender_open_id, cfg.mission_id, app.namespace
    )
    if _is_crm_bot(state, bot) and not effective_text:
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=CRM_APP_GUIDANCE_TEXT if app.fixed_bot else CRM_PREFIX_GUIDANCE_TEXT,
        )
        state.log_event(
            event_id=msg.message_id, decision="crm_prefix_guidance", bot=bot, app=app.name
        )
        return 200
    if effective_text.strip().lower().rstrip(".!") in RESET_KEYWORDS:
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        with state.history.lock(bot, session_id):
            state.history.clear(bot, session_id)
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=HISTORY_RESET_TEXT.format(bot=bot),
        )
        state.log_event(
            event_id=msg.message_id, decision="history_reset", bot=bot, app=app.name
        )
        return 200
    if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
        state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
        return 200
    state.log_event(
        event_id=msg.message_id,
        decision="openmausbot_forward",
        app=app.name,
        chat_id=msg.chat_id,
    )
    threading.Thread(
        target=_run_message_forward,
        args=(state, msg, bot, effective_text, result.identity, session_id, app),
        daemon=True,
    ).start()
    return 200


def handle_message_event(
    state: FrameState, event: dict, app: LarkApp | None = None
) -> int:
    """One message event -> HTTP status. Never raises."""
    app = app or state.default_app
    app.last_event_at = time.time()
    msg = normalize_message_event(event)
    if msg is None:
        state.log_event(decision="drop", reason="bad_event", app=app.name)
        return 200
    # Content-free inbound line: ids + thread shape only (no text, no
    # sender ids), so threading can be checked from the frame log.
    state.log_event(
        event_id=msg.message_id,
        decision="inbound",
        app=app.name,
        root_id=msg.root_id or "",
        parent_id=msg.parent_id or "",
        thread_id=msg.thread_id or "",
        chat_type=msg.chat_type or "",
    )
    if state.seen.contains(state.seen_key(app, msg.message_id)):
        state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
        return 200
    decision = route_message(
        msg,
        bot_open_id=app.bot_open_id,
        allowlist=app.allowlist,
        rate_limiter=state.rate_limiter,
        mission_id=state.config.mission_id,
        allow_all=app.allow_all,
        namespace=app.namespace,
    )
    if decision.action == "route":
        if state.config.forward_to_openmausbot:
            return dispatch_message_to_openmausbot(state, msg, decision, app)
        return handle_routed_message(state, msg, decision, app)
    if decision.action == "refuse":
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=REFUSAL_TEXT,
        )
        state.log_event(event_id=msg.message_id, decision="refuse", reason=decision.reason)
        return 200
    if decision.action == "rate_limited":
        open_id = (msg.sender_id or {}).get("open_id") or ""
        if state.rate_limiter.allow_rate_notice(state.rate_key(app, open_id)):
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                text=RATE_LIMIT_TEXT,
            )
        state.log_event(event_id=msg.message_id, decision="rate_limited")
        return 200
    state.log_event(event_id=msg.message_id, decision="drop", reason=decision.reason)
    return 200


def handle_card_action(
    state: FrameState,
    payload: dict,
    dedupe_key: str | None = None,
    app: LarkApp | None = None,
) -> None:
    """One card action -> enqueue the resolve run (background thread)."""
    cfg = state.config
    app = app or state.default_app
    app.last_event_at = time.time()
    action = payload.get("action") or {}
    value_raw = action.get("value") or ""
    try:
        value = json.loads(value_raw) if isinstance(value_raw, str) else value_raw
    except json.JSONDecodeError:
        logger.warning("Card action value is not JSON: %r", value_raw[:200])
        return
    if not isinstance(value, dict):
        logger.warning("Card action value is not an object: %r", value_raw[:200])
        return
    action_name = value.get("action") or ""
    value_chat_id = value.get("chat_id") or ""
    incident_ref = value.get("incident_ref") or ""
    if not action_name or not value_chat_id:
        logger.warning("Card action missing action/chat_id: %r", value_raw[:200])
        return
    context = payload.get("context") or {}
    open_message_id = context.get("open_message_id") or ""
    context_chat_id = context.get("open_chat_id") or ""
    if context_chat_id and context_chat_id != value_chat_id:
        logger.warning(
            "Card action chat_id mismatch: context=%r value=%r",
            context_chat_id,
            value_chat_id,
        )
        return
    chat_id = context_chat_id or value_chat_id
    if not context_chat_id:
        logger.warning(
            "Card action without context open_chat_id — trusting "
            "value.chat_id; allowlist on the operator is the gate"
        )
    operator = payload.get("operator") or {}
    operator_id = operator.get("operator_id") or {}
    open_id = operator_id.get("open_id") or ""
    union_id = operator_id.get("union_id") or ""
    if not open_id:
        logger.warning("Card action has no operator open_id")
        return
    # Same gate as a message: allowlist + rate limit. A button press
    # on the bot's own card addresses the bot, so the @mention check
    # is skipped (via_card_action=True).
    card_msg = NormalizedMessage(
        message_id=open_message_id,
        root_id=None,
        chat_id=chat_id,
        chat_type="group",
        sender_type="user",
        sender_id=operator_id,
        text=f"[card action {action_name} for {incident_ref}]",
        mentions=[],
        msg_type="text",
    )
    decision = route_message(
        card_msg,
        bot_open_id=app.bot_open_id,
        allowlist=app.allowlist,
        rate_limiter=state.rate_limiter,
        via_card_action=True,
        mission_id=cfg.mission_id,
        allow_all=app.allow_all,
        namespace=app.namespace,
    )
    if decision.action == "refuse":
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=open_message_id,
            text=REFUSAL_TEXT,
        )
        state.log_event(decision="card_refuse", action=action_name, chat_id=chat_id)
        return
    if decision.action == "rate_limited":
        if state.rate_limiter.allow_rate_notice(state.rate_key(app, open_id)):
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=chat_id,
                message_id=open_message_id,
                text=RATE_LIMIT_TEXT,
            )
        state.log_event(decision="card_rate_limited", action=action_name, chat_id=chat_id)
        return
    if decision.action != "route":
        state.log_event(
            decision="card_drop",
            action=action_name,
            chat_id=chat_id,
            reason=decision.reason,
        )
        return
    if cfg.forward_to_openmausbot:
        # Router call: fixed-bot app wins; else chat/sender card rules.
        if app.fixed_bot:
            bot = app.fixed_bot
        else:
            bot, _ = select_openmausbot_bot(
                cfg, text="", chat_id=chat_id, sender_open_id=open_id
            )
        state.log_event(
            event_id=open_message_id,
            decision="openmausbot_route",
            bot=bot,
            app=app.name,
            chat_id=chat_id,
        )
        result = _resolve_identity(
            state, union_id, open_id, bot, open_message_id, app
        )
        if _gate_blocks(state, bot, result.outcome):
            # Before dedupe-mark: re-click works once access is granted.
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=chat_id,
                message_id=open_message_id,
                text=CRM_GATE_REFUSAL_TEXT,
            )
            state.log_event(
                event_id=open_message_id,
                decision="user_blocked",
                reason=result.outcome,
                bot=bot,
                app=app.name,
                chat_id=chat_id,
            )
            return
        if dedupe_key and not state.seen.mark_if_absent(dedupe_key):
            state.log_event(decision="drop", reason="duplicate_card")
            return
        blocks = [identity_block(result.identity)]
        if not _is_crm_bot(state, bot):
            blocks.append(_assistant_guidance(state))
        else:
            blocks.append(CRM_FILE_LINK_GUIDANCE)
        forward_to_openmausbot(
            state,
            text=(
                f"Người dùng bấm nút {action_name} trong Lark. "
                f"Dữ liệu thẻ: {json.dumps(value, ensure_ascii=False)}"
            ),
            chat_id=chat_id,
            message_id=f"{open_message_id}:{action_name}",
            event="lark.card_action",
            payload_extra={
                "action": action_name,
                "value": value,
                "target_bot": bot,
                "sender": {
                    k: v
                    for k, v in (
                        ("union_id", union_id),
                        ("open_id", open_id),
                    )
                    if v
                },
            },
            bot=bot,
            instruction_extra="\n".join(b for b in blocks if b),
            app=app,
        )
        return
    if dedupe_key and not state.seen.mark_if_absent(dedupe_key):
        state.log_event(decision="drop", reason="duplicate_card")
        return
    # Phase 6 (final, F6 hardening — structural checks first, before
    # any resolve/enqueue): an unknown action is refused, and a todo
    # approve/reject tap that names no approval id is refused — both
    # carry no decision the agent can act on, so no execution is
    # created for them. The binding check below it refuses a card
    # whose session is bound to another mission (the card belongs to
    # one mission's runtime, the chat is working under another's).
    # All three checks are fail-open on missing data except the
    # action/approval shape itself: Redis down means "no binding",
    # never "block the card".
    if action_name not in CARD_ACTIONS:
        logger.warning("Card action unknown %r — refusing", action_name)
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=open_message_id,
            text=CARD_UNKNOWN_ACTION_TEXT,
        )
        state.log_event(decision="card_unknown_action", action=action_name, chat_id=chat_id)
        return
    card_session_id = decision.session_id or session_id_for(
        chat_id, open_id, cfg.mission_id, app.namespace
    )
    if action_name in ("todo_approve", "todo_reject"):
        approval_ids = list(value.get("approval_ids") or [])
        if value.get("approval_id") is not None:
            approval_ids.append(value.get("approval_id"))
        if not approval_ids:
            logger.warning(
                "Card action %r without any approval id — refusing", action_name
            )
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=chat_id,
                message_id=open_message_id,
                text=CARD_APPROVAL_MISSING_TEXT,
            )
            state.log_event(
                decision="card_approval_missing", action=action_name, chat_id=chat_id
            )
            return
    from runtime.router.mission_binding import binding_from_raw, binding_key

    bound = binding_from_raw(state.seen.get_key(binding_key(card_session_id)))
    if bound is not None and bound.get("mission_id") not in (None, cfg.mission_id):
        bound_mission = str(bound.get("mission_id"))
        logger.warning(
            "Card action %r refused: session bound to mission %r, card is %r",
            action_name,
            bound_mission,
            cfg.mission_id,
        )
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=open_message_id,
            text=CARD_MISSION_MISMATCH_TEXT.format(
                card_mission=cfg.mission_id, bound_mission=bound_mission
            ),
        )
        state.log_event(
            decision="card_mission_mismatch",
            action=action_name,
            chat_id=chat_id,
            bound_mission=bound_mission,
        )
        return
    # Phase 3 (F6 — minimal gate at the card path, coordinator's
    # choice): resolve the mission runtime from the card input,
    # rules-only. A card action carries its mission (cfg.mission_id)
    # and session, so this is normally determined; an undetermined
    # card (no mission configured) is refused instead of enqueued.
    # The slim record rides in the enqueued input so the layer-2 gate
    # and the todo approval branch can read it without re-deriving.
    from runtime.mission_runtime import (
        resolve_run_mission_runtime,
        slim_runtime_dict,
    )

    card_runtime = resolve_run_mission_runtime(
        {"mission_id": cfg.mission_id},
        {"session_id": card_session_id},
        {"card_action": action_name, "incident_ref": incident_ref},
    )
    if card_runtime is None:
        logger.warning("Card action %r refused: mission runtime undetermined", action_name)
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=open_message_id,
            text=MISSION_UNDETERMINED_TEXT,
        )
        state.log_event(decision="card_mission_undetermined", action=action_name, chat_id=chat_id)
        return
    profile = state.sender_profile(open_id, app)
    try:
        synced = platform_io.sync_user(
            cfg.platform_base_url,
            cfg.platform_api_key,
            open_id=open_id,
            union_id=union_id,
            display_name=profile.get("name") or "",
            contact_email=profile.get("email") or "",
        )
        user_id = synced.get("user_id")
        todo_approval = None
        if action_name == "resolve":
            text = (
                f"Vụ việc {incident_ref} đã được xử lý xong. "
                "Làm retrospective từ history rồi đổi tên group."
            )
        elif action_name in ("todo_approve", "todo_reject"):
            # Phase 3 (F11): a tap on a todo approval card. The
            # decision is applied by the mission graph
            # (deep_agent_node's approval branch) — this path only
            # carries it, like the incident actions above.
            approval_ids = list(value.get("approval_ids") or [])
            if value.get("approval_id") is not None:
                approval_ids.append(value.get("approval_id"))
            approval_decision = "approve" if action_name == "todo_approve" else "reject"
            verb = "đồng ý" if approval_decision == "approve" else "từ chối"
            text = f"Đã {verb} thêm việc (phê duyệt {approval_ids})."
            todo_approval = {
                "approval_ids": approval_ids,
                "decision": approval_decision,
                "chat_id": chat_id,
            }
        else:
            text = f"Hành động {action_name} cho vụ việc {incident_ref}."
        input_data = {
            "message": text,
            "chat_id": chat_id,
            "chat_type": "group",
            "sender_id": operator_id,
            "message_id": open_message_id,
            "root_id": "",
            "action": action_name,
            "card_action": action_name,
            "incident_ref": incident_ref,
            "mission_runtime": slim_runtime_dict(card_runtime),
        }
        if todo_approval is not None:
            input_data["todo_approval"] = todo_approval
        platform_io.enqueue(
            cfg.platform_base_url,
            cfg.platform_api_key,
            mission_id=cfg.mission_id,
            input_data=input_data,
            session_id=card_session_id,
            user_id=user_id,
        )
        state.log_event(
            decision="card_routed",
            action=action_name,
            chat_id=chat_id,
            incident_ref=incident_ref,
        )
    except platform_io.PlatformError as exc:
        state.log_event(
            decision="card_platform_error",
            action=action_name,
            chat_id=chat_id,
            error=str(exc)[:200],
        )
        if state.rate_limiter.allow_platform_down_notice(state.rate_key(app, open_id)):
            platform_io.send_or_reply_text(
                app.app_id,
                app.app_secret,
                chat_id=chat_id,
                message_id=open_message_id,
                text=PLATFORM_DOWN_TEXT,
            )


def dispatch_card_action(
    state: FrameState, payload: dict, app: LarkApp | None = None
) -> str:
    """Dedupe + dispatch one card action. Returns "accepted" or "duplicate"."""
    app = app or state.default_app
    context = payload.get("context") or {}
    action = payload.get("action") or {}
    value_raw = action.get("value") or ""
    dedupe_key = state.seen_key(
        app, f"card:{context.get('open_message_id') or ''}:{value_raw}"
    )
    if state.seen.contains(dedupe_key):
        state.log_event(decision="drop", reason="duplicate_card", app=app.name)
        return "duplicate"
    # Marking happens inside handle_card_action after the identity
    # gate, so a blocked operator can re-click once granted access.
    threading.Thread(
        target=handle_card_action,
        args=(state, payload, dedupe_key, app),
        daemon=True,
    ).start()
    return "accepted"


def _serve_health(handler, state: FrameState) -> bool:
    """Serve /healthz and /readyz. Returns True when the path was handled."""
    path = urlparse(handler.path).path
    if path == "/healthz":
        uptime = int(time.time() - state.started_at)
        now = time.time()
        handler._send_json(
            200,
            {
                "status": "ok",
                "transport": state.config.transport,
                "uptime_seconds": uptime,
                # Per Lark app: WS liveness (null = unknown/webhook)
                # and seconds since its last inbound event.
                "apps": {
                    app.name: {
                        "connected": app.connected,
                        "fixed_bot": app.fixed_bot or None,
                        "last_event_age_seconds": (
                            int(now - app.last_event_at)
                            if app.last_event_at
                            else None
                        ),
                    }
                    for app in state.apps
                },
            },
        )
        return True
    if path == "/readyz":
        ok = platform_io.platform_health(state.config.platform_base_url)
        handler._send_json(
            200 if ok else 503,
            {"status": "ok" if ok else "platform_unreachable"},
        )
        return True
    return False


def make_handler(state: FrameState):
    """Build the request handler bound to one FrameState."""

    class LarkFrameHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A002 - stdlib name
            logger.debug("lark frame http: %s", fmt % args)

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> tuple[dict | None, bytes]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None, b""
            if length > MAX_CONTENT_LENGTH:
                logger.warning("lark frame http: body too large (%s bytes)", length)
                return None, b""
            raw = self.rfile.read(length) if length > 0 else b""
            if not raw:
                return None, raw
            try:
                return json.loads(raw.decode("utf-8")), raw
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None, raw

        def do_GET(self):  # noqa: N802 - stdlib name
            if not _serve_health(self, state):
                self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802 - stdlib name
            path = urlparse(self.path).path
            if path not in ("/lark/events", "/lark/card"):
                self._send_json(404, {"error": "not found"})
                return
            body, raw = self._read_json()
            if body is None:
                self._send_json(400, {"error": "invalid json"})
                return
            # Identify the sending Lark app: signature + decrypt +
            # token/app_id must all verify against ONE app's values.
            # Event headers carry app_id; card callbacks and
            # url_verification carry only the token, which therefore
            # also selects the app (keep the two apps' tokens distinct).
            app = None
            for cand in state.apps:
                if not verify_signature(self.headers, raw, cand.encrypt_key):
                    continue
                try:
                    cand_body = decrypt_payload(body, cand.encrypt_key)
                except ValueError:
                    continue
                cand_header = cand_body.get("header") or {}
                if cand_body.get("type") == "event_callback":
                    if cand_header.get("app_id") != cand.app_id:
                        continue
                    if not _token_matches(
                        cand_header.get("token") or "", cand.verification_token
                    ):
                        continue
                elif cand_body.get("type") in (
                    "card.action.trigger",
                    "url_verification",
                ):
                    if not _token_matches(
                        cand_body.get("token") or "", cand.verification_token
                    ):
                        continue
                app, body = cand, cand_body
                break
            if app is None:
                state.log_event(decision="drop", reason="unverified", path=path)
                self._send_json(401, {"error": "unverified event"})
                return
            if body.get("type") == "url_verification":
                # The challenge must be returned verbatim, within 1s.
                self._send_json(200, {"challenge": body.get("challenge")})
                return
            header = body.get("header") or {}
            if body.get("type") not in ("event_callback", "card.action.trigger"):
                self._send_json(200, {})
                return
            if path == "/lark/events":
                if body.get("type") != "event_callback":
                    self._send_json(200, {})
                    return
                if header.get("event_type") != "im.message.receive_v1":
                    state.log_event(
                        decision="drop",
                        reason="ignored_event",
                        event_type=header.get("event_type"),
                    )
                    self._send_json(200, {})
                    return
                status = handle_message_event(state, body.get("event") or {}, app)
                self._send_json(status, {})
                return
            # /lark/card
            if body.get("type") != "card.action.trigger":
                self._send_json(200, {})
                return
            # Respond first (the card UI waits on it); heavy work runs
            # in a background thread — see dispatch_card_action.
            result = dispatch_card_action(state, body, app)
            toast = "Đã xử lý rồi." if result == "duplicate" else "Đã nhận, bot đang xử lý."
            self._send_json(200, {"toast": {"type": "info", "content": toast}})

    return LarkFrameHandler


def make_health_handler(state: FrameState):
    """Handler serving only /healthz + /readyz (WS mode, D-LARK-18)."""

    class LarkHealthHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A002 - stdlib name
            logger.debug("lark frame health: %s", fmt % args)

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - stdlib name
            if not _serve_health(self, state):
                self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802 - stdlib name
            self._send_json(404, {"error": "not found"})

    return LarkHealthHandler


def start_health_server(
    state: FrameState, host: str | None = None, port: int | None = None
) -> ThreadingHTTPServer:
    """Start the health-only server on a daemon thread; returns the server."""
    host = host if host is not None else state.config.host
    port = port if port is not None else state.config.health_port
    server = ThreadingHTTPServer((host, port), make_health_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="lark-health")
    thread.start()
    logger.info(
        "Lark health server listening on %s:%s (transport=%s)",
        host,
        server.server_address[1],
        state.config.transport,
    )
    return server


def run_webhook(state: FrameState) -> None:
    """Serve the webhook frame forever (ThreadingHTTPServer)."""
    if state.config.transport == "webhook" and (
        not state.config.encrypt_key or not state.config.verification_token
    ):
        raise SystemExit(
            "LARK_ENCRYPT_KEY / LARK_VERIFICATION_TOKEN are required in "
            "webhook mode — without them event verification is fail-open"
        )
    state.ensure_all_bot_open_ids()
    if state.crm_app and not (
        state.crm_app.encrypt_key and state.crm_app.verification_token
    ):
        logger.warning(
            "CRM Lark app in webhook mode without its own "
            "LARK_CRM_ENCRYPT_KEY/LARK_CRM_VERIFICATION_TOKEN — its "
            "events cannot verify and will be refused; the default "
            "app is unaffected"
        )
    server = ThreadingHTTPServer((state.config.host, state.config.port), make_handler(state))
    logger.info(
        "Lark webhook frame listening on %s:%s (transport=%s)",
        state.config.host,
        state.config.port,
        state.config.transport,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
