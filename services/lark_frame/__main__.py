"""Lark frame entrypoint — `python -m services.lark_frame`."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from runtime.env_secrets import getenv_secret
from services.lark_frame import requester_token
from services.lark_frame.bot_schedule import parse_chats
from services.lark_frame.log_redaction import install_secret_redaction
from services.lark_frame.webhook import MISSION_ID, FrameConfig, FrameState, run_webhook

logger = logging.getLogger(__name__)


def _env(name: str, default: str = "") -> str:
    """``$NAME``, or the content of the file named by ``$NAME_FILE``."""
    return getenv_secret(name, default)


def _flag(name: str) -> bool:
    """``$NAME`` is 1/true/yes/on."""
    return _env(name, "").strip().lower() in ("1", "true", "yes", "on")


def _csv(name: str) -> tuple:
    """``$NAME`` as a tuple of non-empty comma-separated values."""
    return tuple(p.strip() for p in _env(name, "").split(",") if p.strip())


def load_env_file(path: Path | None = None) -> Path | None:
    """Load the repo-root .env into os.environ; returns the path loaded."""
    env_path = path or Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return None
    load_dotenv(env_path, override=False)
    return env_path


def _requester_key() -> str:
    """CRM_REQUESTER_KEY; a short key is a mistake, not a weaker setting."""
    key = _env("CRM_REQUESTER_KEY", "").strip()
    if key and len(key) < requester_token.KEY_MIN_LENGTH:
        raise SystemExit(f"CRM_REQUESTER_KEY must have at least {requester_token.KEY_MIN_LENGTH} characters")
    return key


def _runtime_bots() -> dict:
    """LARK_RUNTIME_BOTS: {"<bot name>": "<mission id>"} answered by the agent runtime."""
    raw = _env("LARK_RUNTIME_BOTS", "").strip()
    if not raw:
        return {}
    try:
        bots = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"LARK_RUNTIME_BOTS is not valid JSON: {exc}") from exc
    if not isinstance(bots, dict) or not all(isinstance(v, str) and v for v in bots.values()):
        raise SystemExit('LARK_RUNTIME_BOTS must look like {"<bot name>": "<mission id>"}')
    if bots and not _env("PLATFORM_API_KEY"):
        logger.error(
            "PLATFORM_API_KEY is not set — %s cannot reach the agent runtime "
            "and will answer every message with an error notice",
            ", ".join(bots),
        )
    return bots


def _schedule_chats() -> dict:
    """LARK_SCHEDULE_CHATS; a bad value turns the feature off, not the frame."""
    try:
        return parse_chats(_env("LARK_SCHEDULE_CHATS", ""))
    except ValueError as exc:
        logger.error("LARK_SCHEDULE_CHATS is not valid (%s) — schedule results stay in OpenMausBot", exc)
        return {}


def load_config() -> FrameConfig:
    app_id = _env("LARK_APP_ID")
    app_secret = _env("LARK_APP_SECRET")
    if not app_id or not app_secret:
        raise SystemExit(
            "LARK_APP_ID / LARK_APP_SECRET are not set — create the agent's "
            "own Custom App first (Step 1 of the lark_me plan)"
        )
    allow_all = _env("LARK_ALLOW_ALL", "").lower() in ("1", "true", "yes", "on")
    allowlist = {
        part.strip()
        for part in _env("LARK_ALLOWLIST").split(",")
        if part.strip()
    }
    transport = _env("LARK_TRANSPORT", "webhook").lower()
    if transport not in ("webhook", "websocket"):
        raise SystemExit(f"unknown LARK_TRANSPORT: {transport!r}")
    verification_token = _env("LARK_VERIFICATION_TOKEN")
    encrypt_key = _env("LARK_ENCRYPT_KEY")
    forward_to_openmausbot = _env("LARK_FORWARD_OPENMAUSBOT", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    openmausbot_socket = _env("OPENMAUSBOT_WEBHOOK_SOCKET") or None
    if forward_to_openmausbot and not openmausbot_socket:
        raise SystemExit(
            "LARK_FORWARD_OPENMAUSBOT requires OPENMAUSBOT_WEBHOOK_SOCKET "
            "(the shared Unix socket from the openmausbot service)"
        )
    if not openmausbot_socket and not _env("LARK_MISSION_ID"):
        logger.error(
            "LARK_MISSION_ID is not set — messages routed to the platform "
            "have no mission to run; set it to an existing mission id"
        )
    routes_raw = _env("LARK_OPENMAUSBOT_ROUTES", "").strip()
    openmausbot_routes: dict = {}
    if routes_raw:
        try:
            parsed_routes = json.loads(routes_raw)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"LARK_OPENMAUSBOT_ROUTES is not valid JSON: {exc}") from exc
        if not isinstance(parsed_routes, dict):
            raise SystemExit("LARK_OPENMAUSBOT_ROUTES must be a JSON object")
        openmausbot_routes = parsed_routes
    runtime_bots = _runtime_bots()
    if transport == "webhook" and (not verification_token or not encrypt_key):
        # Fail-fast (P0-1): without these the webhook signature /
        # token checks have nothing to verify against and the frame
        # would accept forged events. WS mode needs neither (the
        # channel SDK authenticates with app_id/app_secret).
        raise SystemExit(
            "LARK_ENCRYPT_KEY / LARK_VERIFICATION_TOKEN are required in "
            "webhook mode — set them in .env (Step 1 of the lark_me plan)"
        )
    # Second Lark app wired 1:1 to Agent_CRM. Partial config disables
    # the feature with a clear log instead of stopping the frame: the
    # default app must keep serving (fail-open, tran 2026-12-16).
    crm_app_id = _env("LARK_CRM_APP_ID")
    crm_app_secret = _env("LARK_CRM_APP_SECRET")
    if bool(crm_app_id) != bool(crm_app_secret):
        logger.error(
            "LARK_CRM_APP_ID / LARK_CRM_APP_SECRET must be set together "
            "— CRM Lark bot disabled, default bot keeps serving"
        )
        crm_app_id = crm_app_secret = ""
    crm_allowlist = {
        part.strip()
        for part in _env("LARK_CRM_ALLOWLIST").split(",")
        if part.strip()
    }
    return FrameConfig(
        app_id=app_id,
        app_secret=app_secret,
        verification_token=verification_token,
        encrypt_key=encrypt_key,
        platform_base_url=_env("PLATFORM_BASE_URL", "http://localhost:8000"),
        platform_api_key=_env("PLATFORM_API_KEY"),
        allowlist=allowlist,
        allow_all=allow_all,
        bot_open_id=_env("LARK_BOT_OPEN_ID") or None,
        host=_env("FRAME_HOST", "0.0.0.0"),
        port=int(_env("FRAME_PORT", "8000") or 8000),
        health_port=int(_env("FRAME_HEALTH_PORT", "8003") or 8003),
        redis_url=_env("REDIS_URL") or None,
        broker_redis_url=_env("CELERY_BROKER_URL") or None,
        transport=transport,
        # No default mission (webhook.MISSION_ID is empty): set
        # LARK_MISSION_ID to the mission this bot runs.
        mission_id=_env("LARK_MISSION_ID", MISSION_ID),
        openmausbot_webhook_socket=openmausbot_socket,
        openmausbot_webhook_credential=(
            _env("OPENMAUSBOT_WEBHOOK_CREDENTIAL") or "/run/openmausbot/webhook.json"
        ),
        openmausbot_api_base=(
            _env("OPENMAUSBOT_API_BASE") or "http://openmausbot:8799"
        ),
        openmausbot_api_token=(
            _env("OPENMAUSBOT_API_TOKEN") or "/run/openmausbot/api-token"
        ),
        openmausbot_reply_timeout=int(
            _env("OPENMAUSBOT_REPLY_TIMEOUT", "180") or 180
        ),
        openmausbot_deliver_timeout=float(
            _env("OPENMAUSBOT_DELIVER_TIMEOUT", "30") or 30
        ),
        openmausbot_deliver_attempts=int(
            _env("OPENMAUSBOT_DELIVER_ATTEMPTS", "3") or 3
        ),
        user_max_inflight=int(_env("LARK_USER_MAX_INFLIGHT", "1") or 1),
        user_max_queued=int(_env("LARK_USER_MAX_QUEUED", "3") or 3),
        user_queue_timeout=float(_env("LARK_USER_QUEUE_TIMEOUT", "300") or 300),
        rate_limit_per_minute=int(_env("LARK_RATE_LIMIT_PER_MINUTE", "10") or 10),
        bot_max_inflight=int(_env("LARK_BOT_MAX_INFLIGHT", "5") or 5),
        bot_max_queued=int(_env("LARK_BOT_MAX_QUEUED", "20") or 20),
        bot_queue_timeout=float(_env("LARK_BOT_QUEUE_TIMEOUT", "300") or 300),
        handler_threads=int(_env("LARK_HANDLER_THREADS", "32") or 32),
        openmausbot_routes=openmausbot_routes,
        runtime_bots=runtime_bots,
        research_mission=_env("LARK_RESEARCH_MISSION", "").strip(),
        files_mcp_url=_env("FILES_MCP_SERVER_URL", "").strip(),
        files_mcp_token=_env("FILE_LINK_MCP_TOKEN"),
        user_service_url=_env("USER_SERVICE_URL"),
        user_service_api_key=_env("USER_SERVICE_API_KEY"),
        # 1/on = identity gate; staff = CRM Staff table. "permission" (the
        # removed crm_access mode) now means staff, so a gate never turns off.
        user_gate=_env("LARK_USER_GATE", "").lower() in ("1", "true", "yes", "on", "staff", "permission"),
        user_gate_mode="staff" if _env("LARK_USER_GATE", "").lower() in ("staff", "permission") else "identity",
        provision_email_domains=tuple(
            d.strip()
            for d in _env("LARK_PROVISION_EMAIL_DOMAINS", "awing.vn").split(",")
            if d.strip()
        ),
        history_max_chars=int(_env("LARK_HISTORY_MAX_CHARS", "7000") or 7000),
        history_ttl_seconds=int(_env("LARK_HISTORY_TTL_SECONDS", "86400") or 86400),
        conversation_log_url=_env("LARK_CONVERSATION_LOG_URL", "").strip(),
        conversation_log_retention_days=int(_env("LARK_CONVERSATION_LOG_RETENTION_DAYS", "180") or 0),
        crm_app_id=crm_app_id,
        crm_app_secret=crm_app_secret,
        crm_bot_name=_env("LARK_CRM_BOT_NAME", "Agent_CRM") or "Agent_CRM",
        crm_allowlist=crm_allowlist,
        crm_bot_open_id=_env("LARK_CRM_BOT_OPEN_ID") or None,
        crm_verification_token=_env("LARK_CRM_VERIFICATION_TOKEN"),
        crm_encrypt_key=_env("LARK_CRM_ENCRYPT_KEY"),
        rich_replies=_flag("LARK_RICH_REPLIES"),
        typing_reaction=_env("LARK_TYPING_REACTION", "").strip(),
        friendly_errors=_flag("LARK_FRIENDLY_ERRORS"),
        ops_alert_emails=_csv("LARK_OPS_ALERT_EMAILS"),
        bot_dialog=_flag("LARK_BOT_DIALOG"),
        bot_dialog_max_turns=int(_env("LARK_BOT_DIALOG_MAX_TURNS", "6") or 6),
        bot_dialog_peers=_env("LARK_BOT_DIALOG_PEERS", "").strip(),
        welcome=_flag("LARK_WELCOME"),
        follow_ups=_flag("LARK_FOLLOW_UPS"),
        crm_buttons=_flag("LARK_CRM_BUTTONS"),
        access_request=_flag("LARK_ACCESS_REQUEST"),
        crm_admin_emails=_csv("LARK_CRM_ADMIN_EMAILS"),
        crm_staff_url=_env("LARK_CRM_STAFF_URL", "").strip(),
        crm_scope=_flag("LARK_CRM_SCOPE"),
        file_intake=_flag("LARK_FILE_INTAKE"),
        file_intake_dir=_env("LARK_FILE_INTAKE_DIR", "/input") or "/input",
        file_intake_max_bytes=int(_env("LARK_FILE_INTAKE_MAX_BYTES", str(20 * 1024 * 1024)) or 20 * 1024 * 1024),
        schedule_chats=_schedule_chats(),
        awing_base_mcp_url=_env("AWING_BASE_MCP_URL", "").strip(),
        awing_base_mcp_token=_env("AWING_BASE_MCP_TOKEN", "").strip(),
        crm_requester_key=_requester_key(),
        crm_requester_ttl=int(_env("CRM_REQUESTER_TTL_SECONDS", "") or requester_token.TTL_SECONDS),
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # The SDK logs its websocket URL (access_key, ticket) on connect —
    # mask credential query params before any handler writes them.
    install_secret_redaction("Lark")
    env_path = load_env_file()
    if env_path is not None:
        logger.info("Lark frame loaded env from %s", env_path)
    config = load_config()
    if not config.platform_api_key and not config.forward_to_openmausbot:
        logger.warning(
            "PLATFORM_API_KEY is empty — the frame cannot call the "
            "platform (every enqueue will fail)"
        )
    if config.allow_all:
        logger.info(
            "LARK_ALLOW_ALL is enabled — any Lark user who can reach the bot "
            "may use it (rate limits and @bot checks still apply)"
        )
    elif not config.allowlist:
        logger.warning(
            "LARK_ALLOWLIST is empty — every sender will be refused "
            "until open_ids are added (or set LARK_ALLOW_ALL=1)"
        )
    state = FrameState(config)
    if state.crm_app:
        logger.info(
            "CRM Lark bot enabled: second app wired 1:1 to MausBot bot %s",
            state.crm_app.fixed_bot,
        )
    if config.transport == "websocket":
        import asyncio

        from services.lark_frame.channel import run_channel

        asyncio.run(run_channel(state))
    else:
        run_webhook(state)


if __name__ == "__main__":
    sys.exit(main())
