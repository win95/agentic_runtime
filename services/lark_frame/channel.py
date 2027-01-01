"""WebSocket frame for the Lark bots (Step 2, D-LARK-15)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from urllib.parse import parse_qs, urlparse

# NOTE: this import MUST stay at module level, never moved inside
# run_channel. lark_oapi/ws/client.py captures
# asyncio.get_event_loop() at import time into a module-global loop
# that start() later drives with run_until_complete. Importing it
# from inside run_channel (under asyncio.run) binds that global to
# the already-running loop, and start() then dies with
# "This event loop is already running" (seen live 2026-11-26).
from lark_oapi.channel import FeishuChannel  # noqa: E402
from lark_oapi.channel.config import InboundConfig  # noqa: E402
from lark_oapi.event.dispatcher_handler import EventDispatcherHandler  # noqa: E402

from services.lark_frame import chat_welcome, deep_research  # noqa: E402
from services.lark_frame.routing import (
    NormalizedMessage,
)
from services.lark_frame.webhook import (
    FrameState,
    LarkApp,
    dispatch_card_action,
    handle_message_event,
    handle_reaction_event,
    start_health_server,
)

logger = logging.getLogger(__name__)

# Retry delay after one app's WS start fails (bad secret, Lark down);
# doubles per failure up to the cap. Other apps keep serving.
WS_RETRY_SECONDS = 30.0
WS_RETRY_MAX_SECONDS = 300.0

try:
    import lark_oapi.channel.channel as _channel_module
    import websockets
    from lark_oapi.ws import client as _ws_client_module
    from lark_oapi.ws.client import Client as _WSClientBase
    from lark_oapi.ws.exception import ClientException, ConnectionClosedException
except Exception:  # noqa: BLE001 — SDK shape changed; single-app fallback
    _WSClientBase = None


if _WSClientBase is not None:

    class _PerAppWSClient(_WSClientBase):
        """Service call: WS client driving its own event loop per app.

        The SDK's Client.start() drives one module-global loop, so two
        apps in one process collide ("event loop already running") and
        one app's handshake can stall the other. This subclass mirrors
        start/_connect/_receive_message_loop with the running loop of
        its own thread; everything else (reconnect, ping, frame
        handling) is inherited unchanged.
        """

        def start(self) -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                try:
                    loop.run_until_complete(self._connect())
                except ClientException as exc:
                    logger.error(self._fmt_log("connect failed, err: {}", exc))
                    raise
                except Exception as exc:  # noqa: BLE001 — mirror SDK start()
                    logger.error(self._fmt_log("connect failed, err: {}", exc))
                    loop.run_until_complete(self._disconnect())
                    if self._auto_reconnect:
                        loop.run_until_complete(self._reconnect())
                    else:
                        raise
                loop.create_task(self._ping_loop())
                loop.run_until_complete(self._sleep_forever())
            finally:
                loop.close()

        @staticmethod
        async def _sleep_forever() -> None:
            while True:
                await asyncio.sleep(3600)

        async def _connect(self) -> None:
            await self._lock.acquire()
            if self._conn is not None:
                return
            try:
                conn_url = _ws_client_module.build_connection_url(
                    self._get_conn_url(), self._connection_host
                )
                query = parse_qs(urlparse(conn_url).query)
                conn = await websockets.connect(
                    conn_url,
                    **_ws_client_module._ws_connect_kwargs(
                        self._connection_headers
                    ),
                )
                self._conn = conn
                self._conn_url = conn_url
                self._conn_id = query["device_id"][0]
                self._service_id = query["service_id"][0]
                logger.info(self._fmt_log("connected to {}", conn_url))
                asyncio.get_running_loop().create_task(
                    self._receive_message_loop()
                )
            except Exception as exc:
                # Mirror the SDK: handshake errors become typed errors.
                from websockets.exceptions import InvalidHandshake

                if isinstance(exc, InvalidHandshake):
                    _ws_client_module._parse_ws_conn_exception(exc)
                raise
            finally:
                self._lock.release()

        async def _receive_message_loop(self) -> None:
            try:
                while True:
                    if self._conn is None:
                        raise ConnectionClosedException("connection is closed")
                    msg = await self._conn.recv()
                    asyncio.get_running_loop().create_task(
                        self._handle_message(msg)
                    )
            except Exception as exc:  # noqa: BLE001 — mirror SDK loop
                logger.error(
                    self._fmt_log("receive message loop exit, err: {}", exc)
                )
                await self._disconnect()
                if self._auto_reconnect:
                    await self._reconnect()
                else:
                    raise

    # FeishuChannel builds its WS client via this module global.
    _channel_module.WSClient = _PerAppWSClient


def normalize_channel_message(msg) -> NormalizedMessage | None:
    """SDK ``InboundMessage`` -> NormalizedMessage."""
    message_id = getattr(msg, "message_id", "") or ""
    conversation = getattr(msg, "conversation", None)
    chat_id = getattr(conversation, "chat_id", "") or ""
    if not message_id or not chat_id:
        return None
    sender = getattr(msg, "sender", None)
    sender_id = {
        "union_id": getattr(sender, "union_id", "") or "",
        "user_id": getattr(sender, "user_id", "") or "",
        "open_id": getattr(sender, "open_id", "") or "",
    }
    mentions = []
    for m in getattr(msg, "mentions", None) or []:
        open_id = getattr(m, "open_id", "") or ""
        if open_id:
            mentions.append(
                {
                    "id": {"open_id": open_id},
                    "key": getattr(m, "key", "") or "",
                    "name": getattr(m, "name", "") or "",
                    "is_bot": bool(getattr(m, "is_bot", False)),
                }
            )
    # The SDK normalizes content into content_text; raw_content_type
    # carries the original Lark msg_type ("text", "image", ...).
    msg_type = getattr(msg, "raw_content_type", "") or "text"
    # Thread fields come from the raw event, not ``reply_to_message_id``:
    # the SDK sets ``reply`` only when parent_id != root_id, so a plain
    # message posted inside a thread (parent == root) would otherwise
    # arrive with no thread info at all, and a quoted reply would carry
    # the parent as if it were the root.
    raw = getattr(msg, "raw", None)
    raw = raw if isinstance(raw, dict) else {}
    root_id = raw.get("root_id") or None
    parent_id = raw.get("parent_id") or getattr(msg, "reply_to_message_id", None) or None
    thread_id = getattr(conversation, "thread_id", None) or raw.get("thread_id") or None
    return NormalizedMessage(
        message_id=message_id,
        root_id=root_id,
        chat_id=chat_id,
        chat_type=getattr(conversation, "chat_type", "") or "",
        sender_type="app" if getattr(sender, "is_bot", False) else "user",
        sender_id=sender_id,
        text=getattr(msg, "content_text", "") or "",
        mentions=[m["id"]["open_id"] for m in mentions],
        mention_names={m["id"]["open_id"]: m["name"] for m in mentions if m["name"]},
        mention_bots=[m["id"]["open_id"] for m in mentions if m["is_bot"]],
        mention_tokens=[t for m in mentions for t in (m["key"], f"@{m['name']}") if t and t != "@"],
        mention_owner={t: m["id"]["open_id"] for m in mentions for t in (m["key"], f"@{m['name']}") if t and t != "@"},
        msg_type=msg_type,
        parent_id=parent_id,
        thread_id=thread_id,
    )


def _on_chat_entered(channel, handler) -> None:
    """Add the "user opened the 1-1 chat" event, which the SDK channel lacks."""
    build = channel._build_dispatcher

    def build_with_chat_entered():
        dispatcher = build()
        extra = (
            EventDispatcherHandler.builder("", "")
            .register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(
                lambda data: channel.schedule(handler(data.event))
            )
            .build()
        )
        for key, processor in extra._processorMap.items():
            dispatcher._processorMap.setdefault(key, processor)
        return dispatcher

    channel._build_dispatcher = build_with_chat_entered


def _build_channel(state: FrameState, app: LarkApp) -> FeishuChannel:
    """Service call: one app's WS channel with app-bound handlers."""
    channel = FeishuChannel(
        app_id=app.app_id,
        app_secret=app.app_secret,
        domain="https://open.larksuite.com",
        # "own" (the SDK default) only passes reactions on messages the SDK
        # itself sent; the frame sends over HTTP, so take all and let the
        # conversation log keep only those on logged bot answers.
        inbound=InboundConfig(
            reaction_notifications="all" if state.conversations.enabled else "off"
        ),
    )

    async def on_message(msg) -> None:
        app.connected = True
        normalized = normalize_channel_message(msg)
        if normalized is None:
            # No message_id / chat_id — visible, not a silent drop.
            state.log_event(decision="drop", reason="unnormalized", app=app.name)
            return
        # File / image messages keep Lark's own content JSON (file_key,
        # file_name, image_key) so the frame can download the attachment.
        raw_msg = getattr(msg, "raw", None)
        raw_content = raw_msg.get("content") if isinstance(raw_msg, dict) else None
        if normalized.msg_type in ("file", "image", "post") and raw_content:
            content_json = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
        else:
            content_json = json.dumps({"text": normalized.text}, ensure_ascii=False)
        # The message path is sync (urllib) — run it off the loop.
        await asyncio.to_thread(handle_message_event, state, {
            "message": {
                "message_id": normalized.message_id,
                "root_id": normalized.root_id,
                "parent_id": normalized.parent_id,
                "thread_id": normalized.thread_id,
                "chat_id": normalized.chat_id,
                "chat_type": normalized.chat_type,
                "message_type": normalized.msg_type,
                "content": content_json,
                # Full mentions (key, name, bot flag): names strip "@AAMP
                # CLI"-style tokens and identify the other bot (LARK_BOT_DIALOG).
                "mentions": [
                    {
                        "id": {"open_id": m},
                        "key": next((t for t, o in normalized.mention_owner.items() if o == m and t.startswith("@_")), ""),
                        "name": normalized.mention_names.get(m, ""),
                        "is_bot": m in normalized.mention_bots,
                    }
                    for m in normalized.mentions
                ],
            },
            "sender": {
                "sender_type": normalized.sender_type,
                "sender_id": normalized.sender_id,
            },
        }, app)

    async def on_card_action(event) -> None:
        app.connected = True
        # Rebuild the webhook-shaped payload from the SDK event so the
        # one card dispatcher serves both transports. The SDK's
        # CardActionEvent carries the card's chat_id — it goes into
        # the context as open_chat_id, the same field the webhook
        # payload carries (see handle_card_action).
        action = getattr(event, "action", None)
        value = getattr(action, "value", None)
        operator = getattr(event, "operator", None)
        payload = {
            "type": "card.action.trigger",
            "action": {"value": value},
            "context": {
                "open_message_id": getattr(event, "message_id", ""),
                "open_chat_id": getattr(event, "chat_id", "") or "",
            },
            "operator": {
                "operator_id": {
                    "open_id": getattr(operator, "open_id", "") or "",
                    "user_id": getattr(operator, "user_id", "") or "",
                    "union_id": getattr(operator, "union_id", "") or "",
                }
            },
        }
        await asyncio.to_thread(dispatch_card_action, state, payload, app)

    async def on_reaction(event) -> None:
        app.connected = True
        raw_event = (getattr(event, "raw", None) or {}).get("event") or {}
        operator = getattr(event, "operator", None)
        await asyncio.to_thread(
            handle_reaction_event,
            state,
            app,
            message_id=getattr(event, "message_id", "") or "",
            emoji_type=getattr(event, "emoji_type", "") or "",
            open_id=getattr(operator, "open_id", "") or "",
            action=getattr(event, "action", "") or "",
            operator_type=str(raw_event.get("operator_type") or "user"),
        )

    async def on_bot_added(event) -> None:
        app.connected = True
        await asyncio.to_thread(chat_welcome.bot_added, state, app, chat_id=getattr(event, "chat_id", "") or "")

    async def on_chat_entered(event) -> None:
        app.connected = True
        operator = getattr(event, "operator_id", None)
        await asyncio.to_thread(
            chat_welcome.chat_entered,
            state,
            app,
            chat_id=getattr(event, "chat_id", "") or "",
            open_id=getattr(operator, "open_id", "") or "",
            last_message_id=getattr(event, "last_message_id", "") or "",
        )

    async def on_reconnecting() -> None:
        app.connected = False
        logger.warning("Lark WS channel reconnecting (app=%s)...", app.name)

    async def on_reconnected() -> None:
        app.connected = True
        logger.info("Lark WS channel reconnected (app=%s)", app.name)

    async def on_error(err) -> None:
        app.connected = False
        logger.warning("Lark WS channel error (app=%s): %s", app.name, err)

    channel.on("message", on_message)
    channel.on("cardAction", on_card_action)
    channel.on("reaction", on_reaction)
    if state.config.welcome and chat_welcome.on_runtime(state, app):
        channel.on("botAdded", on_bot_added)
        _on_chat_entered(channel, on_chat_entered)
    channel.on("reconnecting", on_reconnecting)
    channel.on("reconnected", on_reconnected)
    channel.on("error", on_error)
    return channel


async def _connect(state: FrameState, app: LarkApp, channel) -> None:
    """Run one app's channel on a loop with its own handler thread pool.

    Every handler runs via ``asyncio.to_thread``. It does the checks before a
    turn (identity lookup, Staff gate) and then starts the turn on its own
    thread, so a slow user-service can hold a handler for a few seconds; the
    default pool (CPU count + 4) is small for that.
    """
    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(
        max_workers=max(1, state.config.handler_threads),
        thread_name_prefix=f"lark-{app.name}",
    )
    asyncio.get_running_loop().set_default_executor(executor)
    await channel.connect()


def _serve_app(state: FrameState, app: LarkApp) -> None:
    """Service call: supervise one app's WS; failure never kills others."""
    backoff = WS_RETRY_SECONDS
    while True:
        channel = _build_channel(state, app)
        logger.info(
            "Lark WS channel connecting (app=%s, transport=websocket)...",
            app.name,
        )
        try:
            asyncio.run(_connect(state, app, channel))
        except Exception as exc:  # noqa: BLE001 — one app down, rest serve
            app.connected = False
            logger.error(
                "Lark WS channel failed (app=%s): %s — retrying in %ss; "
                "other Lark apps keep serving",
                app.name,
                exc,
                int(backoff),
            )
            time.sleep(backoff)
            backoff = min(backoff * 2, WS_RETRY_MAX_SECONDS)
            continue
        # A real WS connect() blocks forever; a clean return means the
        # transport ended (or a stub) — do not spin rebuilding it.
        app.connected = False
        logger.warning("Lark WS channel ended (app=%s)", app.name)
        return


async def run_channel(state: FrameState) -> None:
    """Connect every configured app's WS channel forever."""
    # Liveness for the supervisor (D-LARK-18): the channel opens no
    # HTTP server of its own, so the health server runs alongside it
    # on FRAME_HEALTH_PORT (default 8003). Started before connect()
    # so /healthz answers even while a WS is down/reconnecting.
    # A bind failure raises — fail fast at startup.
    start_health_server(state)
    if len(state.apps) > 1 and _WSClientBase is None:
        logger.error(
            "lark_oapi WS client shape changed — per-app loops "
            "unavailable, serving only the default Lark app"
        )
        apps = [state.default_app]
    else:
        apps = state.apps
    state.ensure_all_bot_open_ids()
    state.start_bot_limit_sync()
    deep_research.resume(state)
    state.schedules.start()
    if state.crm_app:
        state.staff.start()  # feed the CRM authorization center (user-service)
    threads = [
        threading.Thread(
            target=_serve_app,
            args=(state, app),
            daemon=True,
            name=f"lark-ws-{app.name}",
        )
        for app in apps
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        await asyncio.to_thread(thread.join)
