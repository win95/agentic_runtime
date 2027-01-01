"""Webhook frame for the Lark bots (Step 2, D-LARK-04/19)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import threading
from pathlib import Path
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from services.lark_frame import openmausbot as omb_io
from services.lark_frame import platform as platform_io
from services.lark_frame import bot_schedule
from services.lark_frame import chat_welcome
from services.lark_frame import crm_actions
from services.lark_frame import deep_research
from services.lark_frame import lark_cards
from services.lark_frame import reply_delivery
from services.lark_frame import requester_token
from services.lark_frame import schedule_admin
from services.lark_frame.bot_dialog import BotDialog
from services.lark_frame.conversation_log import ConversationLog
from services.lark_frame.mcp_client import ping as mcp_ping
from services.lark_frame.mausbot_context import (
    CRM_BOT_NAMES,
    HistoryStore,
    IdentityResolver,
    IdentityResult,
    PermissionDirectory,
    CrmAuthz,
    StaffSync,
    identity_block,
    merge_emails,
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
    BOT_QUEUE_FULL_TEXT,
    BOT_QUEUE_TIMEOUT_TEXT,
    BOT_QUEUE_WAIT_TEXT,
    USER_QUEUE_FULL_TEXT,
    USER_QUEUE_TIMEOUT_TEXT,
    USER_QUEUE_WAIT_TEXT,
    NormalizedMessage,
    RateLimiter,
    UserTurnGate,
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
# Bots answered by the agent runtime (LARK_RUNTIME_BOTS) instead of OpenMausBot.
RUNTIME_MAX_MESSAGE_CHARS = 20_000  # app/schemas/chat.py
# Pictures and PDFs go to the model as they are; it reads other files, and
# bigger PDFs, through its file tool.
MODEL_ATTACHMENT_MAX_BYTES = 5 * 1024 * 1024
_MODEL_MIME = {
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
    b"%PDF": "application/pdf",
}
RUNTIME_DOWN_TEXT = "Mình chưa trả lời được lúc này, bạn thử lại sau ít phút nhé."
RUNTIME_TIMEOUT_TEXT = (
    "Câu này mất nhiều thời gian quá nên mình phải dừng lại. "
    "Bạn thử hỏi gọn hơn nhé."
)
# The daily counters start again at 00:00 UTC (runtime/llm_cost.py).
RUNTIME_OVER_BUDGET_TEXT = (
    "Bot đã dùng hết ngân sách của hôm nay. Bạn thử lại sau 7 giờ sáng nhé."
)
RUNTIME_TOO_LONG_TEXT = "Tin nhắn dài quá, bạn gửi giúp mình dưới 20.000 ký tự nhé."
CRM_GATE_REFUSAL_TEXT = (
    "Bạn chưa có quyền dùng Agent_CRM. Liên hệ admin để được cấp "
    "tài khoản rồi thử lại nhé."
)
CRM_STAFF_GATE_REFUSAL_TEXT = (
    "Bạn chưa có tên trong bảng Staff của CRM nên chưa dùng được Agent_CRM."
)
CRM_APP_GUIDANCE_TEXT = (
    "Bạn nhắn nội dung cần tra cứu CRM nhé, "
    "ví dụ: báo cáo pipeline tuần này."
)
HISTORY_RESET_TEXT = "Đã xóa lịch sử hội thoại với {bot}. Bạn bắt đầu lại nhé."
# One Lark bot per MausBot bot, 1:1. Lark_Assistant refuses CRM requests:
# nothing forwards them to Agent_CRM.
ASSISTANT_CRM_GUIDANCE = (
    "Nếu yêu cầu cần dữ liệu hoặc thao tác CRM bán hàng (khách hàng, deal, "
    "lịch hẹn sale, pipeline, KPI, báo cáo bán hàng): từ chối bằng một câu "
    "ngắn rằng bạn không hỗ trợ việc CRM. Không đoán số liệu, không nhắc "
    "tới bot khác. Ngoại lệ: người dùng bảo đích danh bạn gọi một bot trong "
    "nhóm và có hướng dẫn cách gọi thì cứ gọi."
)
CRM_FILE_LINK_GUIDANCE = (
    "File: tạo file cho người dùng thì ghi vào /home/node/output/ rồi gọi "
    "upload_file_for_download(path, destination=\"auto\", folder=\"personal\", "
    "email=<mã requester ở dòng Người dùng hiện tại, không có mã thì email>, chat_id=\"{chat_id}\"); báo người dùng file "
    "được gửi bằng cách nào (delivered_via) và đưa url nếu có. Người dùng gửi file "
    "cho bạn bằng cách đính kèm trong chat 1-1 hoặc bỏ vào thư mục Lark Drive của "
    "họ (workspace_files action=list/fetch); file nằm dưới /home/node/input/. "
    "Báo cáo để người dùng cùng sửa: viết Markdown, thêm as_doc=true (Lark Docs), "
    "các lần sau dùng workspace_files action=read/update."
)
RESET_KEYWORDS = frozenset({"bắt đầu lại", "/reset"})
# "Góp ý: …" (conversation log on): stored as feedback on the bot answer
# it replies to (else the sender's latest turn), not sent to the bot. The
# colon is required so "góp ý giúp mình …" stays a normal question.
FEEDBACK_PREFIX = re.compile(r"^\s*(?:góp\s*ý|gop\s*y|feedback)\s*[:：]\s*(.+)$", re.IGNORECASE | re.DOTALL)
FEEDBACK_ACK_TEXT = "Cảm ơn bạn, mình đã ghi lại góp ý này để cải thiện câu trả lời."
REACTION_EVENTS = {
    "im.message.reaction.created_v1": "added",
    "im.message.reaction.deleted_v1": "removed",
}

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
    # Mission to enqueue (env LARK_MISSION_ID; no default).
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
    # Hand-off to OpenMausBot: seconds per attempt, attempts (same delivery id).
    openmausbot_deliver_timeout: float = 30.0
    openmausbot_deliver_attempts: int = 3
    # Per user and bot: turns running at once, turns waiting behind them, and
    # how long one may wait (seconds). user_max_inflight <= 0 turns this off.
    user_max_inflight: int = 1
    user_max_queued: int = 3
    user_queue_timeout: float = 300.0
    rate_limit_per_minute: int = 10
    # Per OpenMausBot bot: turns handed off at once (kept equal to OpenMausBot's
    # threads.maxConcurrentPerBot, re-read from its /api/config), turns waiting
    # in line, and how long one may wait. bot_max_inflight <= 0 turns this off.
    bot_max_inflight: int = 5
    bot_max_queued: int = 20
    bot_queue_timeout: float = 300.0
    bot_limit_sync_seconds: float = 600.0
    # Worker threads per Lark app event loop (each turn holds one while it
    # waits for OpenMausBot; the Python default is only CPU count + 4).
    handler_threads: int = 32
    # LARK_RUNTIME_BOTS: bot name -> mission id. These bots are answered by
    # the agent runtime (POST {platform_base_url}/chat), not by OpenMausBot.
    runtime_bots: dict = field(default_factory=dict)
    # LARK_RESEARCH_MISSION: web research on the worker for those bots
    # (deep_research.py); empty = off. Reports become Lark Docs through the
    # file service (FILES_MCP_SERVER_URL); without it they go to the chat.
    research_mission: str = ""
    files_mcp_url: str = ""
    files_mcp_token: str = ""
    # Routing rules JSON: default bot + prefix/chat/sender routes.
    openmausbot_routes: dict = field(default_factory=dict)
    # Identity enrichment via user_service (fail-open; empty = skipped).
    user_service_url: str = ""
    user_service_api_key: str = ""
    # Gate flag (env LARK_USER_GATE, default off): when on, verified
    # unknown/disabled users are blocked from the CRM bot only.
    user_gate: bool = False
    # "identity" (LARK_USER_GATE=1): block verified unknown/disabled users.
    # "staff" (LARK_USER_GATE=staff): only people in the CRM Staff table
    # (email or Lark account), read via AWING_BASE_MCP_URL.
    user_gate_mode: str = "identity"
    # Auto-create unknown senders in user_service from their Lark contact
    # email when it ends with one of these domains. Empty = off. Ignored
    # while the identity gate is on (then admins curate users).
    provision_email_domains: tuple = ("awing.vn",)
    # Conversation history: char cap only (no turn cap), sliding TTL.
    history_max_chars: int = 7000
    history_ttl_seconds: int = 86400
    # Durable log of every turn in Postgres (conversation_log.py), raw
    # material for training/eval data. Empty URL = off.
    conversation_log_url: str = ""
    conversation_log_retention_days: int = 180
    # Second Lark app (env LARK_CRM_APP_ID/SECRET): a dedicated bot in
    # the Lark chat list wired 1:1 to the CRM MausBot bot, so users
    # pick the bot in the chat list. Empty = feature off and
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
    # ---- UX features, every one default off (see reply_delivery.py) ----
    # LARK_RICH_REPLIES: markdown answers as cards (tables, bold, lists).
    rich_replies: bool = False
    # LARK_TYPING_REACTION: emoji type shown on the user's message while
    # the bot works (e.g. "OnIt"); empty = off.
    typing_reaction: str = ""
    # LARK_FRIENDLY_ERRORS: runtime failures -> one Vietnamese line for
    # the user + alert to LARK_OPS_ALERT_EMAILS.
    friendly_errors: bool = False
    ops_alert_emails: tuple = ()
    # LARK_BOT_DIALOG (experiment): the two bots @-call each other in a
    # group ([[HOI_BOT: …]]); see bot_dialog.py.
    bot_dialog: bool = False
    bot_dialog_max_turns: int = 6
    bot_dialog_peers: str = ""
    # LARK_WELCOME / LARK_FOLLOW_UPS: greeting and suggestion bubbles of a bot
    # on the agent runtime (chat_welcome.py).
    welcome: bool = False
    follow_ups: bool = False
    # LARK_CRM_BUTTONS: [[NUT: A | B]] -> one-tap buttons.
    crm_buttons: bool = False
    # LARK_ACCESS_REQUEST: [[XIN_QUYEN]] -> "request access" button that
    # reaches LARK_CRM_ADMIN_EMAILS; the admin adds the Staff row on Base
    # (LARK_CRM_STAFF_URL = link to the table) and taps "Đã thêm xong".
    access_request: bool = False
    crm_admin_emails: tuple = ()
    crm_staff_url: str = ""
    # LARK_CRM_SCOPE: tell Agent_CRM what the person's Base roles allow. Turn
    # on together with AWING_AUTHZ_ENFORCE=1 on awing-base: before the roles
    # have members, the line makes the bot refuse everybody.
    crm_scope: bool = False
    # LARK_SCHEDULE_CHATS: label -> chat id for the results of the CRM bot's own
    # schedules (bot_schedule.py). Empty = off.
    schedule_chats: dict = field(default_factory=dict)
    # awing-base MCP, for the awing_base flag in /healthz. Empty = off.
    awing_base_mcp_url: str = ""
    # Key (JWT, scope "service") for awing-base; "" = no Authorization header.
    awing_base_mcp_token: str = field(default="", repr=False)
    # CRM_REQUESTER_KEY: signs who is asking for the CRM bot's tools
    # (requester_token.py). "" = the bot only gets the email.
    crm_requester_key: str = field(default="", repr=False)
    crm_requester_ttl: int = requester_token.TTL_SECONDS
    # LARK_FILE_INTAKE: a file / image sent 1-1 to the CRM bot, or to a bot
    # on the agent runtime, is saved to
    # file_intake_dir (shared volume, /home/node/input in OpenMausBot) and
    # the bot is told where it is.
    file_intake: bool = False
    file_intake_dir: str = "/input"
    file_intake_max_bytes: int = 20 * 1024 * 1024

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
    display_name: str = ""  # the bot's name in Lark (bot/v3/info app_name)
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
BOT_ID_RETRY_SECONDS = 60.0


class FrameState:
    """Shared frame state (thread-safe by construction)."""

    def __init__(self, config: FrameConfig):
        self.config = config
        self.rate_limiter = RateLimiter(per_minute=config.rate_limit_per_minute)
        self.user_turns = UserTurnGate(
            max_inflight=config.user_max_inflight, max_queued=config.user_max_queued
        )
        self.bot_turns = UserTurnGate(
            max_inflight=config.bot_max_inflight, max_queued=config.bot_max_queued
        )
        self._bot_limit_sync_started = False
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
        self.permissions = PermissionDirectory(
            config.user_service_url, config.user_service_api_key
        )
        # user-service is the CRM authorization center: StaffSync feeds it the
        # Staff table, CrmAuthz asks it who is in.
        self.staff = StaffSync(
            config.awing_base_mcp_url, config.user_service_url, config.user_service_api_key,
            mcp_token=config.awing_base_mcp_token,
        )
        self.crm_authz = CrmAuthz(config.user_service_url, config.user_service_api_key)
        self.history = HistoryStore(
            config.redis_url,
            max_chars=config.history_max_chars,
            ttl_seconds=config.history_ttl_seconds,
        )
        # (app name, open_id) -> (expires_at, {"name", "email"} | None)
        self._contacts: dict[tuple[str, str], tuple[float, dict | None]] = {}
        self._contacts_lock = threading.Lock()
        self.cards = reply_delivery.CardCache(redis_client=getattr(self.seen, "_redis", None))
        self.ops = reply_delivery.OpsAlerter()
        self.schedules = bot_schedule.ScheduleRelay(self)
        self.bot_dialog = (
            BotDialog(config.bot_dialog_max_turns, config.bot_dialog_peers) if config.bot_dialog else None
        )
        self.conversations = ConversationLog(
            config.conversation_log_url, config.conversation_log_retention_days
        )
        self._bot_id_retry_started = False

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

    def crm_admins(self) -> tuple:
        """Service call: CRM admins = env list + user_service crm_admin."""
        return merge_emails(self.config.crm_admin_emails, self.permissions.emails("crm_admin"))

    def ops_alert_emails(self) -> tuple:
        """Service call: ops alert recipients = env list + user_service ops_alert."""
        return merge_emails(self.config.ops_alert_emails, self.permissions.emails("ops_alert"))

    def log_event(self, **fields) -> None:
        """One structured log line per event (for 'bot im lặng' debug)."""
        logger.info("lark event %s", " ".join(f"{k}={v}" for k, v in fields.items()))

    def ensure_bot_open_id(self, app: LarkApp | None = None) -> None:
        """Learn one app's bot open_id once (for @bot detection)."""
        app = app or self.default_app
        # A preset open_id (LARK_BOT_OPEN_ID) still needs the bot's name for
        # bot dialog (BotDialog.learn matches the other bot by name).
        if app.bot_open_id and app.display_name:
            return
        info = platform_io.fetch_bot_info(app.app_id, app.app_secret)
        app.bot_open_id = app.bot_open_id or info.get("open_id") or None
        app.display_name = app.display_name or info.get("app_name") or ""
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
        if any(not app.bot_open_id for app in self.apps):
            self.start_bot_id_retry()

    def sync_bot_limit(self) -> None:
        """Service call: match the per-bot line to OpenMausBot's thread limit."""
        cfg = self.config
        if not self.bot_turns.enabled or not cfg.openmausbot_api_base:
            return
        limit = omb_io.fetch_thread_limit(cfg.openmausbot_api_base, cfg.openmausbot_api_token)
        if limit and limit != self.bot_turns.max_inflight:
            logger.info(
                "per-bot line: OpenMausBot runs %d threads per bot (was %d)",
                limit, self.bot_turns.max_inflight,
            )
            self.bot_turns.set_limit(limit)

    def start_bot_limit_sync(self) -> None:
        """Service call: read OpenMausBot's thread limit now and every few minutes."""
        if self._bot_limit_sync_started or not self.bot_turns.enabled:
            return
        self._bot_limit_sync_started = True

        def loop() -> None:
            while True:
                try:
                    self.sync_bot_limit()
                except Exception as exc:  # noqa: BLE001 — keep the last limit
                    logger.warning("per-bot line: limit sync failed: %s", exc)
                time.sleep(max(30.0, self.config.bot_limit_sync_seconds))

        threading.Thread(target=loop, daemon=True, name="bot-limit-sync").start()

    def start_bot_id_retry(self, interval: float = BOT_ID_RETRY_SECONDS) -> None:
        """Service call: keep trying unknown bot ids (startup DNS/network
        failures otherwise leave group routing in loose mode until restart)."""
        if self._bot_id_retry_started:
            return
        self._bot_id_retry_started = True

        def loop() -> None:
            while any(not app.bot_open_id for app in self.apps):
                time.sleep(interval)
                for app in self.apps:
                    if app.bot_open_id:
                        continue
                    try:
                        found = platform_io.fetch_bot_open_id(app.app_id, app.app_secret)
                    except Exception:  # noqa: BLE001 — retry next round
                        found = None
                    if found:
                        app.bot_open_id = found
                        logger.info("Lark bot open_id resolved on retry (app=%s)", app.name)
            self._bot_id_retry_started = False

        threading.Thread(target=loop, daemon=True, name="lark-bot-id-retry").start()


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
    attachment = {}
    msg_type = message.get("message_type") or ""
    if isinstance(content, dict) and msg_type == "file" and content.get("file_key"):
        attachment = {"kind": "file", "key": content["file_key"], "name": content.get("file_name") or "file"}
    elif isinstance(content, dict) and msg_type == "image" and content.get("image_key"):
        attachment = {"kind": "image", "key": content["image_key"], "name": f"anh-{content['image_key'][-8:]}.png"}
    images = []
    if isinstance(content, dict) and msg_type == "post":
        text, images = chat_welcome.post_content(content)
    mentions = []
    mention_tokens = []
    mention_owner = {}
    mention_names = {}
    mention_bots = []
    for m in message.get("mentions") or []:
        mid = (m or {}).get("id") or {}
        open_id = mid.get("open_id")
        if open_id:
            mentions.append(open_id)
            if (m or {}).get("name"):
                mention_names[open_id] = m["name"]
            if (m or {}).get("is_bot") or (m or {}).get("mentioned_type") == "bot":
                mention_bots.append(open_id)
        for token in ((m or {}).get("key"), f"@{(m or {}).get('name') or ''}"):
            if token and token != "@" and token not in mention_tokens:
                mention_tokens.append(token)
                if open_id:
                    mention_owner[token] = open_id
    if msg_type == "post":  # names, as the SDK gives them in plain text
        for m in message.get("mentions") or []:
            if (m or {}).get("key") and m.get("name"):
                text = re.sub(re.escape(m["key"]) + r"(?!\d)", f"@{m['name']}", text)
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
        mention_tokens=mention_tokens,
        mention_owner=mention_owner,
        attachment=attachment,
        mention_names=mention_names,
        mention_bots=mention_bots,
        images=images,
    )


def strip_leading_mentions(text: str, mention_tokens=()) -> str:
    """Router call: drop every mention at the start of ``text``.

    Uses the event's own mention tokens (key or "@<name>", longest first,
    so names with spaces such as "@AAMP CLI" go whole). Without tokens,
    falls back to one "@word" token.
    """
    stripped = (text or "").strip()
    tokens = sorted({t for t in mention_tokens or () if t}, key=len, reverse=True)
    changed = True
    while changed and stripped.startswith("@"):
        changed = False
        for token in tokens:
            if stripped.startswith(token) and (
                len(stripped) == len(token) or stripped[len(token)].isspace()
            ):
                stripped = stripped[len(token):].strip()
                changed = True
                break
    if not tokens:
        mention = re.match(r"^@\S+(?:\s+(.*))?$", stripped, flags=re.DOTALL)
        if mention:
            stripped = (mention.group(1) or "").strip()
    return stripped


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
    mention_tokens=(),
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
    for without in (
        strip_leading_mentions(stripped, mention_tokens),
        strip_leading_mentions(stripped),
    ):
        if without and without not in candidates:
            candidates.append(without)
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


def forward_to_openmausbot(state: FrameState, *, identity: dict | None = None, **kwargs) -> str | None:
    """Service call: one event -> OpenMausBot -> Lark reply; output or None.

    Same arguments as ``_forward_to_openmausbot``; every turn (whatever its
    outcome) is also written to the conversation log with ``identity``.
    """
    turn = {
        "status": "", "run_id": "", "output": None,
        "email": (identity or {}).get("email") or "",
        "name": (identity or {}).get("display_name") or "",
    }
    started = time.monotonic()
    user_key = _user_turn_key(state, kwargs)
    if user_key and not _enter_user_turn(state, user_key, kwargs, turn):
        _log_turn(state, kwargs, identity, turn, [], started)
        return None
    bot_key = ""
    try:
        bot_key = _bot_turn_key(state, kwargs)
        if bot_key and not _enter_bot_turn(state, bot_key, kwargs, turn):
            bot_key = ""  # never admitted: nothing to release
            _log_turn(state, kwargs, identity, turn, [], started)
            return None
        with platform_io.capture_sent() as sent:
            result = _forward_to_openmausbot(state, turn=turn, **kwargs)
    finally:
        if bot_key:
            state.bot_turns.release(bot_key)
        if user_key:
            state.user_turns.release(user_key)
    _log_turn(state, kwargs, identity, turn, sent, started)
    return result


def _tell(state, args: dict, text: str) -> None:
    """Service call: a short notice to the chat of a forwarded turn."""
    app = args.get("app") or state.default_app
    platform_io.send_or_reply_text(
        app.app_id, app.app_secret,
        chat_id=args.get("chat_id") or "", message_id=args.get("message_id") or "",
        text=text,
    )


def _bot_turn_key(state, args: dict) -> str:
    """Per-bot line key: the OpenMausBot bot the turn goes to."""
    gate = getattr(state, "bot_turns", None)
    if gate is None or not gate.enabled:
        return ""
    return args.get("bot") or "default"


def _enter_bot_turn(state, key: str, args: dict, turn: dict) -> bool:
    """Take one of the bot's OpenMausBot slots, waiting in line; False = not run.

    Bot-to-bot turns take a slot too (they use OpenMausBot threads) but get no
    notices. A user already told to wait in the per-user line is not told again.
    """
    gate = state.bot_turns
    message_id = args.get("message_id") or ""
    quiet = bool(args.get("from_peer"))
    outcome, place = gate.admit(key)
    if outcome == gate.RUN:
        return True
    if outcome == gate.FULL:
        turn["status"] = "bot_queue_full"
        state.log_event(event_id=message_id, decision="bot_queue_full", bot=key)
        if not quiet:
            _tell(state, args, BOT_QUEUE_FULL_TEXT)
        return False
    position = gate.position(key, place)
    if not quiet and not turn.get("notified"):
        _tell(state, args, BOT_QUEUE_WAIT_TEXT.format(position=position))
        turn["notified"] = True
    waited_from = time.monotonic()
    admitted = gate.wait(key, place, state.config.bot_queue_timeout)
    waited_ms = int((time.monotonic() - waited_from) * 1000)
    if not admitted:
        turn["status"] = "bot_queue_timeout"
        state.log_event(
            event_id=message_id, decision="bot_queue_timeout", bot=key, waited_ms=waited_ms,
        )
        if not quiet:
            _tell(state, args, BOT_QUEUE_TIMEOUT_TEXT)
        return False
    state.log_event(
        event_id=message_id, decision="bot_queue_wait", bot=key,
        position=position, waited_ms=waited_ms,
    )
    return True


def _user_turn_key(state, args: dict) -> str:
    """Gate key (bot + sender) for a user's turn; "" when the gate does not apply."""
    gate = getattr(state, "user_turns", None)
    if gate is None or not gate.enabled or args.get("from_peer"):
        return ""  # bot-to-bot turns are not limited
    sender = (args.get("payload_extra") or {}).get("sender") or {}
    open_id = sender.get("open_id") or ""
    if not open_id:
        return ""
    app = args.get("app") or state.default_app
    return f"{args.get('bot') or ''}|{state.rate_key(app, open_id)}"


def _enter_user_turn(state, key: str, args: dict, turn: dict) -> bool:
    """Take this user's turn slot, waiting in line if needed; False = not run.

    Within one chat the Lark SDK already handles messages one at a time; this
    adds the same for one user across chats, so one person cannot hold every
    OpenMausBot slot of a bot. A turn that must wait tells the user once.
    """
    gate = state.user_turns
    message_id = args.get("message_id") or ""

    def tell(text: str) -> None:
        _tell(state, args, text)

    outcome, place = gate.admit(key)
    if outcome == gate.RUN:
        return True
    if outcome == gate.FULL:
        turn["status"] = "queue_full"
        state.log_event(event_id=message_id, decision="user_queue_full", bot=args.get("bot"))
        tell(USER_QUEUE_FULL_TEXT)
        return False
    tell(USER_QUEUE_WAIT_TEXT)
    turn["notified"] = True
    waited_from = time.monotonic()
    admitted = gate.wait(key, place, state.config.user_queue_timeout)
    waited_ms = int((time.monotonic() - waited_from) * 1000)
    if not admitted:
        turn["status"] = "queue_timeout"
        state.log_event(
            event_id=message_id, decision="user_queue_timeout",
            bot=args.get("bot"), waited_ms=waited_ms,
        )
        tell(USER_QUEUE_TIMEOUT_TEXT)
        return False
    state.log_event(
        event_id=message_id, decision="user_queue_wait",
        bot=args.get("bot"), waited_ms=waited_ms,
    )
    return True


def _log_turn(state, args: dict, identity: dict | None, turn: dict, sent: list, started: float) -> None:
    """Service call: one forwarded turn -> conversation log (never raises)."""
    log = getattr(state, "conversations", None)
    if log is None or not log.enabled:
        return
    try:
        extra = args.get("payload_extra") or {}
        sender = extra.get("sender") or {}
        app = args.get("app") or state.default_app
        ident = identity or {}
        log.record(
            bot=args.get("bot") or "",
            app=getattr(app, "name", ""),
            event=args.get("event") or "",
            status=turn.get("status") or "unknown",
            chat_id=args.get("chat_id") or "",
            chat_type=extra.get("chat_type"),
            message_id=args.get("message_id") or "",
            root_id=extra.get("root_id"),
            parent_id=extra.get("parent_id"),
            thread_id=extra.get("thread_id"),
            user_open_id=sender.get("open_id"),
            user_id=ident.get("user_id"),
            user_email=ident.get("email"),
            user_name=ident.get("display_name"),
            from_peer=args.get("from_peer"),
            question=args.get("text") or "",
            answer=turn.get("output"),
            run_id=turn.get("run_id"),
            latency_ms=int((time.monotonic() - started) * 1000),
            reply_message_ids=sent,
        )
    except Exception as exc:  # noqa: BLE001 — logging must not break a reply
        logger.warning("conversation log: turn not recorded: %s", exc)


def _forward_to_openmausbot(
    state: FrameState,
    *,
    turn: dict,
    text: str,
    chat_id: str,
    message_id: str,
    event: str,
    payload_extra: dict | None = None,
    bot: str | None = None,
    instruction_extra: str = "",
    app: LarkApp | None = None,
    dialog_root: str = "",
    from_peer: bool = False,
    session_id: str = "",
) -> str | None:
    """Service call: one event -> the bot -> Lark reply; output or None.

    The bot runs on OpenMausBot, or on the agent runtime when it is listed in
    ``runtime_bots``. ``turn`` gets status/run_id/output."""
    cfg = state.config
    app = app or state.default_app
    if bot and _is_crm_bot(state, bot):
        # CRM answers carry reports, schedules and write previews: let the
        # bot's soul decide length, only forbid process narration.
        instruction = (
            "Trả lời bằng tiếng Việt, chỉ gửi nội dung tin nhắn cho người "
            "dùng Lark, không kể lại quá trình gọi tool. Câu đầu là kết "
            "luận; báo cáo, danh sách, lịch và bản xem trước khi ghi thì "
            "trình bày đủ (bảng hoặc gạch đầu dòng) theo hướng dẫn của bạn."
        )
    else:
        instruction = (
            "Trả lời ngắn gọn bằng tiếng Việt, chỉ gửi nội dung tin nhắn "
            "cho người dùng Lark, không thêm tiêu đề hay giải thích."
        )
    if instruction_extra:
        instruction = f"{instruction}\n{instruction_extra}"
    extra = payload_extra or {}
    # Lark shows bubbles only under the latest message of a 1-1 chat, so such
    # an answer goes into the chat itself, not into a thread under the question.
    plain_p2p = extra.get("chat_type") == "p2p" and not extra.get("thread_id")
    may_suggest = cfg.follow_ups and bot in cfg.runtime_bots and plain_p2p
    if may_suggest:
        instruction = f"{instruction}\n{chat_welcome.FOLLOW_UP_GUIDANCE}"
    may_research = deep_research.enabled(state, bot) and not from_peer
    if may_research:
        instruction = f"{instruction}\n{deep_research.GUIDANCE}"
    if bot in cfg.runtime_bots:
        output = _ask_runtime(
            state, app, turn=turn, bot=bot, text=text, context=instruction,
            chat_id=chat_id, message_id=message_id,
            attachments=extra.get("attachments") or [],
        )
    else:
        output = _ask_openmausbot(
            state, app, turn=turn, bot=bot, text=text, instruction=instruction,
            chat_id=chat_id, message_id=message_id, event=event, payload_extra=payload_extra,
        )
    if output is None:
        return None
    run_id = turn["run_id"]
    if dialog_root and _bot_dialog_send(
        state, app, chat_id=chat_id, message_id=message_id, output=output,
        dialog_root=dialog_root, from_peer=from_peer, run_id=run_id,
    ):
        turn["status"] = "bot_dialog"
        return lark_cards.parse_directives(output).text or output
    d = lark_cards.parse_directives(output)
    if may_research and d.research:
        notice = deep_research.start(
            state, app, topic=d.research, bot=bot, session_id=session_id,
            chat_id=chat_id, message_id=message_id, in_thread=not plain_p2p,
            asker=str((extra.get("sender") or {}).get("open_id") or ""),
            email=turn.get("email") or "", name=turn.get("name") or "",
        )
        output = turn["output"] = f"{d.text}\n\n{notice}".strip()
        d = lark_cards.parse_directives(output)
    suggest = may_suggest and d.follow_ups and not d.buttons
    if not reply_delivery.deliver_reply(
        state,
        app,
        chat_id=chat_id,
        message_id=message_id,
        output=output,
        bot=bot or "",
        in_thread=not suggest,
        asker="" if from_peer else str((extra.get("sender") or {}).get("open_id") or ""),
    ):
        state.log_event(
            event_id=message_id,
            decision="openmausbot_reply_failed",
            run_id=run_id,
        )
        turn["status"] = "reply_failed"
        return None
    turn["status"] = "replied"
    if suggest:
        platform_io.push_follow_ups(
            app.app_id, app.app_secret, message_id=platform_io.last_sent(), texts=d.follow_ups
        )
    state.log_event(
        event_id=message_id,
        decision="openmausbot_replied",
        run_id=run_id,
        chat_id=chat_id,
    )
    # History keeps the answer without UI directives.
    return d.text or output


def _model_attachment(attachment: dict) -> list[dict]:
    """Router call: a picture or PDF the model can look at itself, else []."""
    data = Path(attachment["path"]).read_bytes()
    mime = next((m for magic, m in _MODEL_MIME.items() if data.startswith(magic)), "")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    if not mime or len(data) > MODEL_ATTACHMENT_MAX_BYTES:
        return []
    return [{"name": attachment["name"][:255], "mime": mime, "data": base64.b64encode(data).decode("ascii")}]


def _ask_runtime(
    state, app, *, turn, bot, text, context, chat_id, message_id, attachments=()
) -> str | None:
    """Service call: one turn on the agent runtime; None = the user was told why not."""
    cfg = state.config

    def fail(status: str, notice: str, error: str = "") -> None:
        turn["status"] = status
        state.log_event(event_id=message_id, decision=f"runtime_{status}", bot=bot, error=error[:200])
        if error and cfg.friendly_errors:
            state.ops.alert(state, f"runtime_{status}", f"bot={bot} {error}")
        platform_io.send_or_reply_text(
            app.app_id, app.app_secret, chat_id=chat_id, message_id=message_id, text=notice
        )

    if len(text) > RUNTIME_MAX_MESSAGE_CHARS:
        return fail("too_long", RUNTIME_TOO_LONG_TEXT)
    try:
        answer = platform_io.chat(
            cfg.platform_base_url,
            cfg.platform_api_key,
            mission_id=cfg.runtime_bots[bot],
            # "@bot" alone, or pictures without words.
            message=text.strip() or ("Xem ảnh này." if attachments else "[Người dùng chỉ gọi tên bạn]"),
            context=context,
            chat_id=chat_id,
            user_email=turn.get("email") or "",
            attachments=[m for a in attachments for m in _model_attachment(a)],
            timeout=cfg.openmausbot_reply_timeout,
        )
    except Exception as exc:  # noqa: BLE001 — bridge must not kill the frame
        if getattr(exc, "status", None) == 504:
            return fail("timeout", RUNTIME_TIMEOUT_TEXT, str(exc))
        if getattr(exc, "status", None) == 429:
            return fail("over_budget", RUNTIME_OVER_BUDGET_TEXT, str(exc))
        return fail("error", RUNTIME_DOWN_TEXT, str(exc))
    turn["run_id"] = str(answer.get("run_id") or "")
    turn["output"] = str(answer.get("reply") or "")
    if not turn["output"]:
        return fail("no_output", RUNTIME_DOWN_TEXT, "empty reply")
    state.log_event(
        event_id=message_id, decision="runtime_run", bot=bot, run_id=turn["run_id"],
        tools=answer.get("tools_used"), cost_usd=answer.get("cost_usd"),
    )
    return turn["output"]


def _ask_openmausbot(
    state, app, *, turn, bot, text, instruction, chat_id, message_id, event, payload_extra
) -> str | None:
    """Service call: one turn on OpenMausBot; None = the user was told why not."""
    cfg = state.config
    delivery_id = f"lark:{message_id or uuid.uuid4().hex}"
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
        receipt = omb_io.deliver_with_retry(
            cfg.openmausbot_webhook_socket or "",
            cfg.openmausbot_webhook_credential,
            payload,
            delivery_id,
            timeout=cfg.openmausbot_deliver_timeout,
            attempts=cfg.openmausbot_deliver_attempts,
            bot=bot,
            on_retry=lambda attempt, exc: state.log_event(
                event_id=message_id,
                decision="openmausbot_deliver_retry",
                attempt=attempt,
                error=str(exc)[:200],
            ),
        )
    except Exception as exc:  # noqa: BLE001 — bridge must not kill the frame
        state.log_event(
            event_id=message_id,
            decision="openmausbot_deliver_error",
            error=str(exc)[:200],
        )
        turn["status"] = "deliver_error"
        if cfg.friendly_errors:
            state.ops.alert(state, "openmausbot_deliver_error", f"bot={bot} {exc}")
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=OPENMAUSBOT_DOWN_TEXT,
        )
        return None
    run_id = str(receipt.get("runId") or "")
    turn["run_id"] = run_id
    if not run_id:
        turn["status"] = "no_run"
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
    # The signed code never leaves this frame: not to Lark, history or the log.
    output = requester_token.scrub(output)
    turn["output"] = output
    if not output:
        turn["status"] = "no_output"
        state.log_event(event_id=message_id, decision="openmausbot_no_output", run_id=run_id)
        if cfg.friendly_errors:
            state.ops.alert(state, "openmausbot_no_output", f"bot={bot} run={run_id} (timeout hoặc không có câu trả lời)")
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=OPENMAUSBOT_DOWN_TEXT,
        )
        return None
    if cfg.friendly_errors and reply_delivery.looks_like_failure(output):
        turn["status"] = "run_failed"
        state.log_event(event_id=message_id, decision="openmausbot_run_failed", run_id=run_id)
        state.ops.alert(state, "openmausbot_run_failed", f"bot={bot} run={run_id}: {output[:300]}")
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=chat_id,
            message_id=message_id,
            text=reply_delivery.FRIENDLY_ERROR_TEXT,
        )
        return None
    return output


def _bot_dialog_send(state, app, *, chat_id, message_id, output, dialog_root, from_peer, run_id) -> bool:
    """Service call (LARK_BOT_DIALOG): @-call the other bot. True = reply fully sent here.

    An answer to the other bot goes back to it as one @-mention message.
    An answer to a person is delivered as usual (caller), then a
    [[HOI_BOT: …]] request follows as an @-mention message.
    """
    dialog = state.bot_dialog
    d = lark_cards.parse_directives(output)
    if not from_peer and not d.ask_bot:
        return False
    other = next((a for a in state.apps if a.name != app.name), None)
    peer_id = dialog.peer_id(app.name)
    if other is None or not peer_id:
        state.log_event(event_id=message_id, decision="bot_dialog_peer_unknown", app=app.name)
        return False
    if dialog.take_turn(chat_id, dialog_root) is None:
        state.log_event(event_id=message_id, decision="bot_dialog_limit", app=app.name)
        return False
    if from_peer:
        body = "\n\n".join(p for p in (d.text, d.ask_bot) if p)
    else:
        if d.text and not reply_delivery.deliver_reply(
            state, app, chat_id=chat_id, message_id=message_id, output=d.text
        ):
            state.log_event(event_id=message_id, decision="openmausbot_reply_failed", run_id=run_id)
        body = d.ask_bot
    sent = platform_io.send_or_reply_text(
        app.app_id,
        app.app_secret,
        chat_id=chat_id,
        message_id=message_id,
        text=BotDialog.mention_text(peer_id, other.display_name or other.name, body),
    )
    state.log_event(
        event_id=message_id,
        decision="bot_dialog_call" if sent else "bot_dialog_call_failed",
        app=app.name,
        to=other.name,
        run_id=run_id,
    )
    return True


def _is_crm_bot(state: FrameState, bot: str) -> bool:
    """Router call: CRM bot by known name or configured CRM bot name."""
    return bot in CRM_BOT_NAMES or bot == state.config.crm_bot_name


def _gate_blocks(
    state: FrameState, bot: str, outcome: str, identity: dict | None = None, open_id: str = ""
) -> bool:
    """Router call: gate on + CRM bot, and the sender may not use it.

    identity mode: verified unknown/disabled in user_service.
    staff mode: user-service (authorization center, fed from the CRM Staff
    table) says the sender is not in Staff; no answer lets everyone through."""
    cfg = state.config
    if not cfg.user_gate or not _is_crm_bot(state, bot):
        return False
    if cfg.user_gate_mode == "staff":
        email = str((identity or {}).get("email") or "")
        member = state.crm_authz.in_staff(email=email, open_id=open_id)
        if member is None:
            state.log_event(decision="crm_authz_unavailable", bot=bot)
            return False
        return not member
    return outcome in ("unknown", "disabled")


def _send_gate_refusal(state: FrameState, app, *, chat_id: str, message_id: str) -> None:
    """Service call: tell a blocked sender why; staff mode offers the request button."""
    if state.config.user_gate_mode == "staff":
        reply_delivery.deliver_reply(
            state,
            app,
            chat_id=chat_id,
            message_id=message_id,
            output=f"{CRM_STAFF_GATE_REFUSAL_TEXT}\n\n[[XIN_QUYEN]]",
        )
        return
    platform_io.send_or_reply_text(
        app.app_id, app.app_secret, chat_id=chat_id, message_id=message_id, text=CRM_GATE_REFUSAL_TEXT
    )


def _assistant_guidance(state: FrameState) -> str:
    """Service call: refuse CRM requests ("" without a CRM app)."""
    return ASSISTANT_CRM_GUIDANCE if state.crm_app else ""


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
    if result.outcome == "unknown":
        result = _provision_identity(state, union_id, open_id, event_id, app) or result
    if not result.identity and open_id:
        # user_service is optional: without a record there (not set up,
        # down, or sender not in it) the identity line still comes from
        # the Lark contact directory, for every sender. The outcome is
        # kept, so LARK_USER_GATE keeps blocking exactly as before.
        profile = state.sender_profile(open_id, app)
        if profile.get("name") or profile.get("email"):
            result = IdentityResult(
                result.outcome,
                {
                    "user_id": "",
                    "display_name": str(profile.get("name") or ""),
                    "email": str(profile.get("email") or ""),
                    "role": "",
                    "source": "lark_contact",
                },
            )
    state.log_event(
        event_id=event_id,
        decision="identity_lookup",
        outcome=result.outcome,
        bot=bot,
        app=app.name,
        user_id=(result.identity or {}).get("user_id", ""),
    )
    return result


def _provision_identity(state, union_id, open_id, event_id, app):
    """Service call: create an unknown sender from their Lark contact; or None."""
    cfg = state.config
    domains = tuple(d.lower().lstrip("@") for d in cfg.provision_email_domains or () if d)
    # The identity gate lets admins curate accounts; the staff gate does not
    # look at accounts, so creating them stays on.
    identity_gate = cfg.user_gate and cfg.user_gate_mode != "staff"
    if identity_gate or not domains or not open_id:
        return None
    profile = state.sender_profile(open_id, app)
    email = str(profile.get("email") or "").strip().lower()
    if not email or not email.rsplit("@", 1)[-1] in domains:
        return None
    result = state.identity.provision(
        union_id=union_id,
        open_id=open_id,
        email=email,
        display_name=str(profile.get("name") or ""),
        app_name=app.name,
    )
    state.log_event(
        event_id=event_id,
        decision="identity_provisioned",
        outcome=result.outcome,
        app=app.name,
        user_id=(result.identity or {}).get("user_id", ""),
    )
    return result if result.outcome in ("resolved", "disabled") else None


def _fixed_bot_text(text: str, mention_tokens=()) -> str:
    """Router call: text for a fixed-bot app (the bot's own mention stripped)."""
    return strip_leading_mentions(text, mention_tokens)


def _run_message_forward(
    state, msg, bot, effective_text, identity, session_id, app=None, from_peer=False, attachments=()
) -> None:
    """Service call: history load -> forward -> store, serialized per session."""
    app = app or state.default_app
    with reply_delivery.typing_reaction(state, app, msg.message_id):
        if msg.images and state.config.file_intake:
            attachments = [*attachments, *_post_images(state, app, msg, identity)]
        _forward_turn(
            state,
            app=app,
            bot=bot,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=effective_text,
            identity=identity,
            session_id=session_id,
            extra={
                "chat_type": msg.chat_type,
                "sender": {k: v for k, v in (msg.sender_id or {}).items() if v},
                "root_id": msg.root_id or "",
                "parent_id": msg.parent_id or "",
                "thread_id": msg.thread_id or "",
                "message_type": msg.msg_type,
                "target_bot": bot,
                **({"attachments": list(attachments)} if attachments else {}),
            },
            dialog_root=(
                (msg.root_id or msg.message_id)
                if state.bot_dialog is not None and msg.chat_type in ("group", "topic")
                else ""
            ),
            from_peer=from_peer,
        )


def _forward_turn(
    state,
    *,
    app,
    bot,
    chat_id,
    message_id,
    text,
    identity,
    session_id,
    extra,
    event="lark.message.receive_v1",
    dialog_root="",
    from_peer=False,
) -> None:
    """Service call: one user turn with history."""
    with state.history.lock(bot, session_id):
        blocks = [
            _identity_line(state, bot, identity),
            state.history.load_block(bot, session_id),
        ]
        if dialog_root:
            blocks.append(BotDialog.guidance(app, state.apps))
        crm = _is_crm_bot(state, bot)
        if crm and not from_peer:
            blocks.insert(1, _scope_block(state, identity, extra))
        if crm:
            blocks.append(state.schedules.reply_context(extra))
        blocks.append(CRM_FILE_LINK_GUIDANCE.format(chat_id=chat_id) if crm else _assistant_guidance(state))
        output = forward_to_openmausbot(
            state,
            text=text,
            chat_id=chat_id,
            message_id=message_id,
            event=event,
            payload_extra=extra,
            bot=bot,
            instruction_extra="\n".join(b for b in blocks if b),
            app=app,
            identity=identity,
            dialog_root=dialog_root,
            from_peer=from_peer,
            session_id=session_id,
        )
        if output:
            state.history.store(
                bot,
                session_id,
                sender=(identity or {}).get("display_name") or "",
                text=text,
                reply=output,
            )


def _identity_line(state, bot: str, identity: dict | None) -> str:
    """Service call: who is asking; the CRM bot also gets the signed code."""
    code = ""
    if _is_crm_bot(state, bot):
        cfg = state.config
        code = requester_token.sign(cfg.crm_requester_key, (identity or {}).get("email") or "", cfg.crm_requester_ttl)
    return identity_block(identity, code)


def _scope_block(state, identity: dict | None, extra: dict | None) -> str:
    """Service call: "Phạm vi dữ liệu CRM …" for Agent_CRM, from user-service.

    Lets the bot refuse an over-scope question at once; awing-base enforces
    the same scope on every tool call. "" when LARK_CRM_SCOPE is off or
    user-service cannot answer."""
    if not state.config.crm_scope:
        return ""
    email = str((identity or {}).get("email") or "")
    open_id = str(((extra or {}).get("sender") or {}).get("open_id") or "")
    return state.crm_authz.scope_line(email=email, open_id=open_id)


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
        # Dedicated Lark bot -> its MausBot bot, 1:1.
        # Strip only this bot's own mention: other people's mentions are
        # content the CRM bot should see (as before multi-token stripping).
        own = [t for t, o in (msg.mention_owner or {}).items() if o and o == app.bot_open_id]
        bot, effective_text = app.fixed_bot, _fixed_bot_text(msg.text, own)
    else:
        bot, effective_text = select_openmausbot_bot(
            cfg,
            text=msg.text,
            chat_id=msg.chat_id,
            sender_open_id=sender_open_id,
            mention_tokens=msg.mention_tokens,
        )
    state.log_event(
        event_id=msg.message_id,
        decision="openmausbot_route",
        bot=bot,
        app=app.name,
        chat_id=msg.chat_id,
    )
    from_peer = decision.reason == "peer_bot"
    if from_peer and (
        state.bot_dialog is None or sender_open_id != state.bot_dialog.peer_id(app.name)
    ):
        # Only this frame's other bot (learned/pinned open_id) may call;
        # third-party bots in the group are ignored.
        state.log_event(event_id=msg.message_id, decision="drop", reason="bot_dialog_unknown_bot", app=app.name)
        return 200
    if from_peer:
        # The other bot of this frame: no user identity, no user gate.
        result = IdentityResult("peer_bot", None)
    else:
        result = _resolve_identity(
            state, union_id, sender_open_id, bot, msg.message_id, app
        )
    if not from_peer and _gate_blocks(state, bot, result.outcome, result.identity, sender_open_id):
        # Not marked seen: after being granted access the same
        # message can be sent again and will pass. The refusal text
        # shares the hourly refusal budget so a blocked sender
        # spamming cannot make the bot spam back.
        if state.rate_limiter.allow_refusal(state.rate_key(app, sender_open_id)):
            _send_gate_refusal(state, app, chat_id=msg.chat_id, message_id=msg.message_id)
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
    feedback = FEEDBACK_PREFIX.match(effective_text or "") if state.conversations.enabled else None
    if feedback and not from_peer and not msg.attachment:
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        state.conversations.feedback(
            "comment",
            value=feedback.group(1).strip(),
            message_id=msg.parent_id or "",
            bot=bot,
            app=app.name,
            chat_id=msg.chat_id,
            user_open_id=sender_open_id,
            user_email=(result.identity or {}).get("email") or "",
        )
        platform_io.send_or_reply_text(
            app.app_id, app.app_secret, chat_id=msg.chat_id, message_id=msg.message_id, text=FEEDBACK_ACK_TEXT
        )
        state.log_event(event_id=msg.message_id, decision="feedback_comment", bot=bot, app=app.name)
        return 200
    if msg.attachment:
        return _dispatch_attachment(state, msg, bot, result.identity, session_id, app)
    if _is_crm_bot(state, bot) and not effective_text:
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=CRM_APP_GUIDANCE_TEXT,
        )
        state.log_event(
            event_id=msg.message_id, decision="crm_empty_guidance", bot=bot, app=app.name
        )
        return 200
    if app is state.crm_app and cfg.schedule_chats and not from_peer and schedule_admin.is_command(effective_text):
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        threading.Thread(
            target=schedule_admin.send_list,
            args=(state, app),
            kwargs={
                "chat_id": msg.chat_id, "chat_type": msg.chat_type,
                "message_id": msg.message_id, "open_id": sender_open_id,
            },
            daemon=True,
        ).start()
        return 200
    if effective_text.strip().lower().rstrip(".!") in RESET_KEYWORDS:
        if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
            state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
            return 200
        with state.history.lock(bot, session_id):
            state.history.clear(bot, session_id)
        state.conversations.feedback(
            "reset", bot=bot, app=app.name, chat_id=msg.chat_id,
            user_open_id=sender_open_id, user_email=(result.identity or {}).get("email") or "",
        )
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
        kwargs={"from_peer": from_peer},
        daemon=True,
    ).start()
    return 200


FILE_INTAKE_FAILED_TEXT = (
    "Mình chưa tải được file bạn gửi ({reason}). Bạn thử gửi lại, hoặc bỏ file "
    "vào thư mục Lark Drive mình chia sẻ (hỏi mình «thư mục của tôi ở đâu»)."
)
_SAFE_NAME = re.compile(r"[^\w.@-]+", re.UNICODE)


def _save_attachment(state, app, msg, identity, att) -> tuple[Path, int]:
    """Service call: download one file/image into the sender's intake folder."""
    cfg = state.config
    who = (identity or {}).get("email") or (msg.sender_id or {}).get("open_id") or "unknown"
    name = _SAFE_NAME.sub("-", att.get("name") or "file").strip("-")[:120] or "file"
    data = platform_io.download_message_resource(
        app.app_id,
        app.app_secret,
        message_id=msg.message_id,
        key=att["key"],
        kind=att["kind"],
        max_bytes=cfg.file_intake_max_bytes,
    )
    folder = Path(cfg.file_intake_dir) / "chat" / _SAFE_NAME.sub("-", who.lower()) / time.strftime("%Y%m%d")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{time.strftime('%H%M%S')}-{name}"
    target.write_bytes(data)
    return target, len(data)


def _post_images(state, app, msg, identity) -> list[dict]:
    """Service call: pictures inside a rich-text message; a failed one is skipped."""
    out = []
    for key in msg.images:
        name = f"anh-{key[-8:]}.png"
        try:
            path, _ = _save_attachment(state, app, msg, identity, {"kind": "image", "key": key, "name": name})
            out.append({"path": str(path), "name": name})
        except Exception as exc:  # noqa: BLE001 — answer the text anyway
            state.log_event(event_id=msg.message_id, decision="file_intake_failed", error=str(exc)[:200])
    return out


def _dispatch_attachment(state, msg, bot, identity, session_id, app) -> int:
    """Router call: save a file/image sent 1-1, then tell the bot where it is."""
    cfg = state.config
    if not state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
        state.log_event(event_id=msg.message_id, decision="drop", reason="duplicate")
        return 200
    att = msg.attachment
    try:
        target, size = _save_attachment(state, app, msg, identity, att)
    except Exception as exc:  # noqa: BLE001 — tell the user, never crash
        state.log_event(event_id=msg.message_id, decision="file_intake_failed", error=str(exc)[:200])
        platform_io.send_or_reply_text(
            app.app_id,
            app.app_secret,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            text=FILE_INTAKE_FAILED_TEXT.format(reason=str(exc)[:120]),
        )
        return 200
    name = target.name
    bot_path = f"/home/node/input/{target.relative_to(cfg.file_intake_dir).as_posix()}"
    kind = "ảnh" if att["kind"] == "image" else "file"
    on_runtime = bot in cfg.runtime_bots
    examples = "đối chiếu, báo cáo" if on_runtime else "nhập vào CRM, đối chiếu, báo cáo"
    text = (
        f"[Người dùng gửi {kind}] {att.get('name')}\n"
        f"Đã lưu tại {bot_path} ({size} bytes). Đọc file này. Nếu tin nhắn "
        "trước của người dùng đã nói cần làm gì với file thì làm luôn; nếu chưa, "
        f"tóm tắt ngắn nội dung file và hỏi người dùng muốn làm gì (ví dụ {examples})."
    )
    state.log_event(event_id=msg.message_id, decision="file_intake", kind=att["kind"], size=size, app=app.name)
    threading.Thread(
        target=_run_message_forward,
        args=(state, msg, bot, text, identity, session_id, app),
        # Only the runtime takes the file itself; OpenMausBot reads the path.
        kwargs={"attachments": [{"path": str(target), "name": att.get("name") or name}]} if on_runtime else {},
        daemon=True,
    ).start()
    return 200


def _takes_files(state: FrameState, app: LarkApp) -> bool:
    """Router call: may users send this app files 1-1 (LARK_FILE_INTAKE)?

    The CRM app, and the default app once its default bot is on the runtime."""
    return state.config.file_intake and bool(app.fixed_bot or chat_welcome.on_runtime(state, app))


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
    if state.bot_dialog is not None:
        state.bot_dialog.learn(app, state.apps, msg)
    decision = route_message(
        msg,
        bot_open_id=app.bot_open_id,
        allowlist=app.allowlist,
        rate_limiter=state.rate_limiter,
        mission_id=state.config.mission_id,
        allow_all=app.allow_all,
        namespace=app.namespace,
        allow_files=_takes_files(state, app),
        accept_bots=state.bot_dialog is not None,
        allow_post=chat_welcome.on_runtime(state, app),
    )
    if decision.reason == "not_text" and state.seen.mark_if_absent(state.seen_key(app, msg.message_id)):
        chat_welcome.notice_unread(state, app, msg)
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
        # The access request / answer buttons are how a blocked person gets
        # in (and the answer checks the tapper is an admin), so they pass;
        # the schedule buttons check for an admin too.
        own_check = action_name in crm_actions.ACCESS_ACTIONS or action_name in schedule_admin.ACTIONS
        if not own_check and _gate_blocks(
            state, bot, result.outcome, result.identity, open_id
        ):
            # Before dedupe-mark: re-click works once access is granted.
            if state.rate_limiter.allow_refusal(state.rate_key(app, open_id)):
                _send_gate_refusal(state, app, chat_id=chat_id, message_id=open_message_id)
            state.log_event(
                event_id=open_message_id,
                decision="user_blocked",
                reason=result.outcome,
                bot=bot,
                app=app.name,
                chat_id=chat_id,
            )
            return
        if action_name in schedule_admin.ACTIONS:
            schedule_admin.handle_tap(
                state, app, action=action_name, value=value, card_message_id=open_message_id,
                chat_id=chat_id, open_id=open_id,
            )
            return
        if action_name in crm_actions.FRAME_ACTIONS:
            _handle_frame_card_action(
                state,
                app,
                action_name=action_name,
                value=value,
                card_message_id=open_message_id,
                chat_id=chat_id,
                open_id=open_id,
                bot=bot,
                identity=result.identity,
                session_id=decision.session_id
                or session_id_for(chat_id, open_id, cfg.mission_id, app.namespace),
            )
            return
        if dedupe_key and not state.seen.mark_if_absent(dedupe_key):
            state.log_event(decision="drop", reason="duplicate_card")
            return
        blocks = [_identity_line(state, bot, result.identity)]
        if not _is_crm_bot(state, bot):
            blocks.append(_assistant_guidance(state))
        else:
            blocks.append(_scope_block(state, result.identity, {"sender": {"open_id": open_id}}))
            blocks.append(CRM_FILE_LINK_GUIDANCE.format(chat_id=chat_id))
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
            identity=result.identity,
        )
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
    # Dedupe only once the card passed the refusal checks above: a
    # refused click does not consume the key, so the same click can
    # go through once the binding/shape problem is fixed.
    if dedupe_key and not state.seen.mark_if_absent(dedupe_key):
        state.log_event(decision="drop", reason="duplicate_card")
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


def _handle_frame_card_action(
    state, app, *, action_name, value, card_message_id, chat_id, open_id, bot, identity, session_id
) -> None:
    """Service call: buttons the frame owns (choices, access requests)."""
    cfg = state.config
    if action_name == "crm_choice":
        if not cfg.crm_buttons:
            return
        choice = str(value.get("choice") or "").strip()[:60]
        asker = str(value.get("asker") or "")
        if asker and asker != open_id:
            # In a group anyone sees the buttons; a tap is an answer (often the
            # OK for a write) to what the bot asked one person.
            crm_actions.refuse_choice(state, app, card_message_id=card_message_id)
            return
        on_card = crm_actions.card_text(state, card_message_id)
        if not choice or not crm_actions.claim_choice(
            state, app, card_message_id=card_message_id, choice=choice
        ):
            return
        # Always the bot behind the tapped app: the card's own "bot" value
        # must not route Lark_Assistant's users to Agent_CRM.
        text = f"[Bấm nút] {choice}"
        if on_card:
            text += f"\n(Nút nằm dưới tin này của bot: {on_card})"
        extra = {"chat_type": "", "sender": {"open_id": open_id}, "target_bot": bot, "via": "card_button"}
        state.conversations.feedback(
            "button", value=choice, message_id=card_message_id, bot=bot, app=app.name,
            chat_id=chat_id, user_open_id=open_id, user_email=(identity or {}).get("email") or "",
        )
        state.log_event(decision="crm_choice", app=app.name, bot=bot)
        _forward_turn(
            state, app=app, bot=bot, chat_id=chat_id, message_id=card_message_id,
            text=text, identity=identity, session_id=session_id, extra=extra,
            event="lark.card_action",
        )
        return
    if not cfg.access_request:
        return
    if action_name == "crm_access_request":
        crm_actions.handle_access_request(state, app, card_message_id=card_message_id, open_id=open_id)
    elif action_name in ("crm_access_grant", "crm_access_deny"):
        crm_actions.handle_access_answer(
            state, app, action=action_name, value=value, card_message_id=card_message_id, open_id=open_id
        )


def handle_reaction_event(
    state: FrameState,
    app: LarkApp,
    *,
    message_id: str,
    emoji_type: str,
    open_id: str,
    action: str,
    operator_type: str = "user",
) -> None:
    """Router call: an emoji added/removed on a message -> feedback.

    Only people count (the bot's own typing reaction is an app operator);
    the conversation log keeps it only when the message is a logged bot
    answer (bot_messages), so reactions elsewhere in a group are ignored.
    """
    log = state.conversations
    if not log.enabled or not message_id or not emoji_type or not open_id:
        return
    if operator_type and operator_type != "user":
        return
    email = ""
    if action == "added":
        try:
            email = state.sender_profile(open_id, app).get("email") or ""
        except Exception:  # noqa: BLE001 — feedback without email is still feedback
            email = ""
    log.feedback(
        "reaction",
        value=emoji_type,
        message_id=message_id,
        app=app.name,
        user_open_id=open_id,
        user_email=email,
        removed=action == "removed",
    )
    state.log_event(decision="feedback_reaction", app=app.name, emoji=emoji_type, action=action)


def _reaction_from_webhook(body: dict) -> dict | None:
    """Router call: webhook reaction event -> handle_reaction_event kwargs."""
    action = REACTION_EVENTS.get((body.get("header") or {}).get("event_type") or "")
    if action is None:
        return None
    event = body.get("event") or {}
    return {
        "message_id": str(event.get("message_id") or ""),
        "emoji_type": str((event.get("reaction_type") or {}).get("emoji_type") or ""),
        "open_id": str((event.get("user_id") or {}).get("open_id") or ""),
        "operator_type": str(event.get("operator_type") or "user"),
        "action": action,
    }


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


_AWING_HEALTH: dict = {"at": 0.0, "ok": None}


def _awing_base_health(state: FrameState):
    """Service call: awing-base MCP reachable? (cached 60 s; None = not set)."""
    url = state.config.awing_base_mcp_url
    if not url:
        return None
    now = time.time()
    if now - _AWING_HEALTH["at"] > 60:
        _AWING_HEALTH["ok"] = mcp_ping(url, token=state.config.awing_base_mcp_token)
        _AWING_HEALTH["at"] = now
        if _AWING_HEALTH["ok"] is False and state.config.friendly_errors:
            state.ops.alert(state, "awing_base_down", f"awing-base MCP không trả lời: {url}")
    return _AWING_HEALTH["ok"]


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
                "awing_base": _awing_base_health(state),
                # Per OpenMausBot bot: turns handed off now / waiting in line.
                "bot_queue": {
                    "limit": state.bot_turns.max_inflight,
                    "bots": state.bot_turns.snapshot(),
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
                reaction = _reaction_from_webhook(body)
                if reaction is not None:
                    handle_reaction_event(state, app, **reaction)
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
    state.start_bot_limit_sync()
    deep_research.resume(state)
    state.schedules.start()
    if state.crm_app:
        state.staff.start()  # feed the CRM authorization center (user-service)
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
