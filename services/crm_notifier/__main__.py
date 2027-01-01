"""crm-notifier: proactive Lark messages for Agent_CRM users.

`python -m services.crm_notifier`. Every job reads CRM data through the
awing-base MCP tools (no LLM: cheap, exact) and DMs a card from the CRM
Lark app. Off unless CRM_NOTIFY_ENABLED=1, and in dry-run by default.

Jobs (CRM_NOTIFY_JOBS, comma-separated):
- ``morning``  weekdays at CRM_MORNING_AT: today's activities + own deals not
  updated for CRM_STALE_DAYS (top CRM_STALE_MAX). Nothing to say -> no message.
- ``meeting``  CRM_REMIND_BEFORE_MIN minutes before an activity starts.
- ``followup`` CRM_FOLLOWUP_AFTER_MIN after an unfinished activity ends:
  "Buổi X thế nào?" with buttons Xong / Dời lịch / Huỷ lịch (taps reach
  Agent_CRM through lark-frame, LARK_CRM_BUTTONS must be on).
- ``weekly``   Mondays at CRM_WEEKLY_AT: dept summary to every BU leader.

Safety: CRM_NOTIFY_DRY_RUN=1 (default) sends every message to
CRM_NOTIFY_ADMIN_EMAILS instead, headed "[Thử nghiệm] … gửi cho X".
Recipients: CRM_NOTIFY_RECIPIENTS = comma-separated emails, or "all" (every
active Staff member with an email). Each message is sent once (Redis keys).
Every sent message is also written to that user's Agent_CRM history, so a
reply such as "deal số 2 đã chốt" has its context.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from runtime.env_secrets import getenv_secret
from services.lark_frame import lark_cards
from services.lark_frame import platform as platform_io
from services.lark_frame import requester_token
from services.lark_frame.mausbot_context import HistoryStore, PermissionDirectory, merge_emails
from services.lark_frame.mcp_client import McpClient, McpError, bearer
from services.lark_frame.reply_delivery import CardCache
from services.lark_frame.routing import DEFAULT_LARK_MISSION_ID, session_id_for

logger = logging.getLogger("crm_notifier")
TZ = timezone(timedelta(hours=7))
TICK_SECONDS = 60
ACTIVITY_REFRESH_SECONDS = 15 * 60
SENT_TTL_SECONDS = 3 * 24 * 3600


def _env(name: str, default: str = "") -> str:
    return getenv_secret(name, default)


def _flag(name: str, default: bool = False) -> bool:
    raw = _env(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def _csv(name: str) -> list[str]:
    return [p.strip() for p in _env(name, "").split(",") if p.strip()]


def _hhmm(raw: str, default: str) -> tuple[int, int]:
    try:
        h, m = (raw or default).split(":")
        return int(h), int(m)
    except ValueError:
        h, m = default.split(":")
        return int(h), int(m)


@dataclass
class Config:
    enabled: bool
    dry_run: bool
    app_id: str
    app_secret: str
    mcp_url: str
    mcp_token: str
    requester_key: str
    redis_url: str
    recipients: list[str]
    admin_emails: list[str]
    jobs: set[str]
    morning_at: tuple[int, int]
    weekly_at: tuple[int, int]
    stale_days: int
    stale_max: int
    remind_before_min: int
    followup_after_min: int
    crm_bot: str
    mission_id: str
    history_max_chars: int
    history_ttl_seconds: int
    user_service_url: str = ""
    user_service_api_key: str = ""

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            enabled=_flag("CRM_NOTIFY_ENABLED"),
            dry_run=_flag("CRM_NOTIFY_DRY_RUN", default=True),
            app_id=_env("LARK_CRM_APP_ID"),
            app_secret=_env("LARK_CRM_APP_SECRET"),
            mcp_url=_env("AWING_BASE_MCP_URL"),
            mcp_token=_env("AWING_BASE_MCP_TOKEN"),
            requester_key=_env("CRM_REQUESTER_KEY"),
            redis_url=_env("REDIS_URL"),
            recipients=_csv("CRM_NOTIFY_RECIPIENTS"),
            admin_emails=_csv("CRM_NOTIFY_ADMIN_EMAILS"),
            jobs=set(_csv("CRM_NOTIFY_JOBS") or ["morning", "meeting", "followup", "weekly"]),
            morning_at=_hhmm(_env("CRM_MORNING_AT"), "08:30"),
            weekly_at=_hhmm(_env("CRM_WEEKLY_AT"), "08:00"),
            stale_days=int(_env("CRM_STALE_DAYS", "14") or 14),
            stale_max=int(_env("CRM_STALE_MAX", "10") or 10),
            remind_before_min=int(_env("CRM_REMIND_BEFORE_MIN", "30") or 30),
            followup_after_min=int(_env("CRM_FOLLOWUP_AFTER_MIN", "15") or 15),
            crm_bot=_env("LARK_CRM_BOT_NAME", "Agent_CRM") or "Agent_CRM",
            mission_id=_env("LARK_MISSION_ID", DEFAULT_LARK_MISSION_ID),
            history_max_chars=int(_env("LARK_HISTORY_MAX_CHARS", "7000") or 7000),
            history_ttl_seconds=int(_env("LARK_HISTORY_TTL_SECONDS", "86400") or 86400),
            user_service_url=_env("USER_SERVICE_URL"),
            user_service_api_key=_env("USER_SERVICE_API_KEY"),
        )

    def problems(self) -> list[str]:
        out = []
        if not (self.app_id and self.app_secret):
            out.append("LARK_CRM_APP_ID / LARK_CRM_APP_SECRET")
        if not self.mcp_url:
            out.append("AWING_BASE_MCP_URL")
        if not self.redis_url:
            out.append("REDIS_URL (gửi một lần / lịch sử)")
        has_directory = bool(self.user_service_url and self.user_service_api_key)
        if not self.recipients and not has_directory:
            out.append("CRM_NOTIFY_RECIPIENTS (hoặc USER_SERVICE_URL + quyền crm_notify)")
        if self.dry_run and not self.admin_emails and not has_directory:
            out.append("CRM_NOTIFY_ADMIN_EMAILS (hoặc quyền crm_admin trong user-service) khi dry-run")
        return out


@dataclass
class Person:
    name: str
    email: str
    dept: str = ""
    is_leader: bool = False


@dataclass
class Notifier:
    cfg: Config
    mcp_factory: object = None
    redis: object = None
    history: HistoryStore | None = None
    cards: CardCache | None = None
    _activities: dict = field(default_factory=dict)  # email -> (fetched_at, items)

    def __post_init__(self) -> None:
        self.mcp_factory = self.mcp_factory or (lambda: McpClient(self.cfg.mcp_url, headers=bearer(self.cfg.mcp_token)))
        if self.redis is None and self.cfg.redis_url:
            import redis as redis_lib

            self.redis = redis_lib.Redis.from_url(self.cfg.redis_url, socket_connect_timeout=3, socket_timeout=5)
        self.history = self.history or HistoryStore(
            client=self.redis, max_chars=self.cfg.history_max_chars, ttl_seconds=self.cfg.history_ttl_seconds
        )
        self.cards = self.cards or CardCache(redis_client=self.redis)
        self.directory = PermissionDirectory(self.cfg.user_service_url, self.cfg.user_service_api_key)

    def recipients(self) -> list[str]:
        """CRM_NOTIFY_RECIPIENTS, else user-service holders of crm_notify."""
        return list(self.cfg.recipients) or self.directory.emails("crm_notify")

    def admins(self) -> list[str]:
        return list(merge_emails(self.cfg.admin_emails, self.directory.emails("crm_admin")))

    # ------------------------------------------------------------ plumbing

    def _once(self, key: str) -> bool:
        """True the first time ``key`` is claimed (per SENT_TTL)."""
        if self.redis is None:
            return False
        return bool(self.redis.set(f"crm_notify:{key}", "1", nx=True, ex=SENT_TTL_SECONDS))

    def _release(self, key: str) -> None:
        if self.redis is not None:
            self.redis.delete(f"crm_notify:{key}")

    def mcp(self, tool: str, args: dict) -> dict:
        return self.mcp_factory().data(tool, args)

    def requester(self, person: Person) -> str:
        """The signed code for this person; their email while no key is set."""
        return requester_token.sign(self.cfg.requester_key, person.email) or person.email

    def people(self) -> list[Person]:
        staff = self.mcp("crm_lookup", {"kind": "staff"})["items"]
        wanted = {e.lower() for e in self.recipients()}
        everyone = "all" in wanted
        out = []
        for s in staff:
            email = (s.get("email") or "").lower()
            if email and (everyone or email in wanted):
                out.append(Person(s.get("name") or email, email, s.get("dept") or "", bool(s.get("is_leader"))))
        return out

    def send(self, person: Person, text: str, *, header: str, buttons: list[str] | None = None, kind: str) -> bool:
        """DM one card (dry-run: to admins), write it to Agent_CRM history."""
        targets = self.admins() if self.cfg.dry_run else [person.email]
        if self.cfg.dry_run:
            text = f"_[Thử nghiệm] Tin «{kind}» sẽ gửi cho {person.name} ({person.email})._\n\n{text}"
        ok = False
        for email in targets:
            doc = lark_cards.card(lark_cards.markdown_elements(text), header=header)
            sent = platform_io.send_card_to_email(self.cfg.app_id, self.cfg.app_secret, email=email, card=doc)
            if not sent or not sent.get("message_id"):
                logger.warning("send failed kind=%s to=%s", kind, "admin" if self.cfg.dry_run else "user")
                continue
            ok = True
            chat_id = sent.get("chat_id") or ""
            if buttons and chat_id:
                doc["body"]["elements"].append(
                    lark_cards.button_row(
                        [
                            (b, {"action": "crm_choice", "chat_id": chat_id, "choice": b, "bot": self.cfg.crm_bot})
                            for b in buttons
                        ]
                    )
                )
                platform_io.patch_card(self.cfg.app_id, self.cfg.app_secret, message_id=sent["message_id"], card=doc)
            self.cards.put(sent["message_id"], doc)
            self._remember(email, chat_id, text, kind)
        logger.info("sent kind=%s ok=%s dry_run=%s", kind, ok, self.cfg.dry_run)
        return ok

    def _remember(self, email: str, chat_id: str, text: str, kind: str) -> None:
        open_id = platform_io.open_id_for_email(self.cfg.app_id, self.cfg.app_secret, email=email)
        if not open_id or not chat_id:
            return
        session = session_id_for(chat_id, open_id, self.cfg.mission_id, "crm")
        self.history.store(
            self.cfg.crm_bot,
            session,
            sender="Hệ thống",
            text=f"[Tin nhắc tự động: {kind}]",
            reply=text,
        )

    # ------------------------------------------------------------ jobs

    def morning(self, now: datetime) -> None:
        day = now.strftime("%Y-%m-%d")
        for p in self.people():
            key = f"morning:{p.email}:{day}"
            if not self._once(key):
                continue
            try:
                text = self.morning_text(p, now)
            except McpError as exc:
                logger.warning("morning: data failed for a recipient: %s", exc)
                self._release(key)
                continue
            if not text:
                continue
            if not self.send(p, text, header=f"Việc hôm nay · {now.strftime('%d/%m')}", kind="morning"):
                self._release(key)

    def morning_text(self, p: Person, now: datetime) -> str:
        today = now.strftime("%Y-%m-%d")
        acts = self.mcp("activity_list", {"requester": self.requester(p), "from_date": today, "to_date": today, "include_completed": False})
        stale = self.mcp("crm_report", {"kind": "stale_deals", "requester": self.requester(p), "days": self.cfg.stale_days, "limit": self.cfg.stale_max})
        lines = []
        items = acts.get("items") or []
        if items:
            lines.append("**Lịch hôm nay**")
            for a in items:
                who = ", ".join(x["name"] for x in (a.get("clients") or a.get("deals") or []) if x.get("name"))
                lines.append(f"- {(a.get('start') or '')[-5:]} · {a.get('type')}: {a.get('title')}" + (f" ({who})" if who else ""))
        if stale.get("count"):
            lines.append("")
            lines.append(f"**Deal quá {stale['stale_days']} ngày chưa cập nhật: {stale['count']}**")
            for i, d in enumerate(stale.get("items") or [], start=1):
                lines.append(f"{i}. {d['name']} · {d['stage']} · {d['days']} ngày")
            if stale["count"] > len(stale.get("items") or []):
                lines.append(f"_… và {stale['count'] - len(stale['items'])} deal nữa. Nhắn «xuất deal bị bỏ quên ra Excel» để lấy đủ._")
        if p.is_leader:
            try:
                team = self.mcp("crm_report", {"kind": "dept_summary", "requester": self.requester(p), "days": self.cfg.stale_days})
                lines.append("")
                lines.append(f"**Phòng {team['dept']}:** {team['stale_total']} deal bị bỏ quên, {len(team.get('no_activity_7d') or [])} người chưa ghi lịch tuần qua.")
            except McpError:
                pass
        if not lines:
            return ""
        lines.append("")
        lines.append("_Trả lời tin này để cập nhật, ví dụ: «deal số 2 đã gửi báo giá», «dời lịch 10h sang 14h»._")
        return f"Chào {p.name},\n\n" + "\n".join(lines)

    def _activities_for(self, p: Person, now: datetime) -> list[dict]:
        hit = self._activities.get(p.email)
        if hit and time.time() - hit[0] < ACTIVITY_REFRESH_SECONDS:
            return hit[1]
        start = (now - timedelta(hours=6)).strftime("%Y-%m-%d")
        end = (now + timedelta(days=1)).strftime("%Y-%m-%d")
        items = self.mcp("activity_list", {"requester": self.requester(p), "from_date": start, "to_date": end, "limit": 100}).get("items") or []
        self._activities[p.email] = (time.time(), items)
        return items

    def meetings(self, now: datetime) -> None:
        do_remind = "meeting" in self.cfg.jobs
        do_follow = "followup" in self.cfg.jobs
        for p in self.people():
            try:
                items = self._activities_for(p, now)
            except McpError as exc:
                logger.warning("meeting: data failed: %s", exc)
                continue
            for a in items:
                start = _parse(a.get("start_raw"))
                end = _parse(a.get("end_raw")) or (start + timedelta(hours=1) if start else None)
                if not start or a.get("status") == "Completed":
                    continue
                rid = a.get("record_id")
                lead = (start - now).total_seconds() / 60
                if do_remind and 0 < lead <= self.cfg.remind_before_min and self._once(f"remind:{rid}:{start:%Y%m%d%H%M}"):
                    self.send(p, _activity_text(a, f"⏰ **{int(lead)} phút nữa:** {a.get('title')}"), header="Sắp tới lịch hẹn", kind="meeting")
                since_end = (now - end).total_seconds() / 60 if end else -1
                if do_follow and self.cfg.followup_after_min <= since_end <= 6 * 60 and self._once(f"followup:{rid}:{end:%Y%m%d%H%M}"):
                    body = _activity_text(
                        a,
                        f"**Buổi «{a.get('title')}» thế nào?**",
                        tail=f"_Activity {rid}. Bấm nút hoặc trả lời một câu kết quả, mình sẽ ghi vào CRM (có xem trước)._",
                    )
                    self.send(p, body, header="Cập nhật sau lịch hẹn", buttons=["Xong", "Dời lịch", "Huỷ lịch"], kind="followup")

    def weekly(self, now: datetime) -> None:
        week = now.strftime("%G-W%V")
        for p in self.people():
            if not p.is_leader or not self._once(f"weekly:{p.email}:{week}"):
                continue
            try:
                s = self.mcp("crm_report", {"kind": "dept_summary", "requester": self.requester(p), "days": self.cfg.stale_days})
            except McpError as exc:
                logger.warning("weekly: data failed: %s", exc)
                self._release(f"weekly:{p.email}:{week}")
                continue
            if not self.send(p, weekly_text(s), header=f"Báo cáo tuần · Phòng {s.get('dept')}", kind="weekly"):
                self._release(f"weekly:{p.email}:{week}")

    # ------------------------------------------------------------ loop

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now(TZ)
        weekday = now.weekday()
        if "morning" in self.cfg.jobs and weekday < 5 and (now.hour, now.minute) >= self.cfg.morning_at and now.hour < 12:
            self.morning(now)
        if {"meeting", "followup"} & self.cfg.jobs:
            self.meetings(now)
        if "weekly" in self.cfg.jobs and weekday == 0 and (now.hour, now.minute) >= self.cfg.weekly_at and now.hour < 12:
            self.weekly(now)


def _parse(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    except ValueError:
        return None


def _activity_text(a: dict, title: str, tail: str = "") -> str:
    lines = [title, f"- Thời gian: {a.get('start')} → {(a.get('end') or '')[-5:]}", f"- Loại: {a.get('type')}"]
    for label, key in (("Deal", "deals"), ("Khách hàng", "clients"), ("Người liên hệ", "contacts")):
        names = ", ".join(x["name"] for x in a.get(key) or [] if x.get("name"))
        if names:
            lines.append(f"- {label}: {names}")
    if a.get("description"):
        lines.append(f"- Ghi chú: {a['description'][:200]}")
    if tail:
        lines += ["", tail]
    return "\n".join(lines)


def weekly_text(s: dict) -> str:
    stages = s.get("deals_by_stage") or {}
    lines = [
        f"**Tổng quan ({s.get('as_of')})**",
        f"- Deal đang mở: {s.get('open_total')}",
        f"- Deal quá {s.get('stale_days')} ngày chưa cập nhật: {s.get('stale_total')}",
        f"- Lịch đã ghi 7 ngày qua: {s.get('activities_7d_total')}",
        "",
        "| Stage | Số deal |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in stages.items()],
        "",
        "| Người | Đang mở | Bị bỏ quên | Lịch 7 ngày |",
        "|---|---|---|---|",
        *[f"| {p['name']} | {p['open']} | {p['stale']} | {p['activities_7d']} |" for p in (s.get("people") or [])[:30]],
    ]
    idle = s.get("no_activity_7d") or []
    if idle:
        lines += ["", f"**Chưa ghi lịch tuần qua ({len(idle)}):** " + ", ".join(idle[:20]) + (" …" if len(idle) > 20 else "")]
    lines += ["", "_Nhắn Agent_CRM «xuất deal bị bỏ quên của phòng ra Excel» để lấy danh sách chi tiết._"]
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from services.lark_frame.__main__ import load_env_file
    from services.lark_frame.log_redaction import install_secret_redaction

    install_secret_redaction("crm_notifier")
    load_env_file()
    cfg = Config.from_env()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    if not cfg.enabled:
        logger.info("crm-notifier disabled (CRM_NOTIFY_ENABLED is not 1) — idle")
        stop.wait()
        return 0
    missing = cfg.problems()
    if missing:
        logger.error("crm-notifier not started, missing: %s", ", ".join(missing))
        stop.wait()
        return 1
    logger.info(
        "crm-notifier on: jobs=%s dry_run=%s recipients=%s",
        ",".join(sorted(cfg.jobs)),
        cfg.dry_run,
        "all" if "all" in cfg.recipients else len(cfg.recipients),
    )
    notifier = Notifier(cfg)
    while not stop.is_set():
        try:
            notifier.tick()
        except Exception:  # noqa: BLE001 — next tick retries
            logger.exception("tick failed")
        stop.wait(TICK_SECONDS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
