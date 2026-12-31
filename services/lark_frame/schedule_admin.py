"""The CRM bot's schedules, seen and managed from Lark.

- «lịch của bot» sent to the CRM bot answers with a card: each schedule, when
  it runs next, how the last run went. Schedules that post in no Lark group are
  listed only for a CRM admin asking in a private chat.
- CRM admins get buttons there: run now, pause, resume. Who taps is checked
  again on each tap (a card in a group can be tapped by anyone).
- ``alert``: a schedule that gave no result is reported to the CRM admins in
  private, with buttons to run it again or pause it.

Schedules are made and edited in OpenMausBot. Their prompt holds the bot's CRM
identity: it never goes into a card or a log.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone

from services.lark_frame import crm_actions, lark_cards, openmausbot
from services.lark_frame import platform as platform_io

logger = logging.getLogger(__name__)

TZ = timezone(timedelta(hours=7))
KEYWORDS = frozenset({"lịch của bot", "lịch tự chạy", "/lịch", "/lich"})
ACTIONS = {"schedule_run": "chạy", "schedule_pause": "tạm dừng", "schedule_resume": "bật lại"}
MAX_LISTED = 12
DOUBLE_TAP_SECONDS = 10
HISTORY_SECONDS = 8 * 24 * 3600
ENDED = ("completed", "failed", "missed", "cancelled")

UNAVAILABLE_TEXT = (
    "Chưa đọc được lịch của bot (OpenMausBot không trả lời). Bạn thử lại sau ít phút nhé."
)
NOT_ADMIN_TEXT = "Chỉ admin CRM chạy, tạm dừng hoặc bật lại được lịch của bot."
EMPTY_TEXT = "Bot chưa có lịch tự chạy nào đăng lên Lark."

_DAYS = ("CN", "T2", "T3", "T4", "T5", "T6", "T7")
_CRON_DAYS = {name: i for i, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))}
_LABEL = re.compile(r"^\s*\[([^\[\]]+)\]\s*(.*)$", re.DOTALL)
# Two quick taps on "Chạy ngay" must not start two runs.
_run_lock = threading.Lock()


def split_name(name: str) -> tuple[str, str]:
    """``"[sale] Lịch hôm nay"`` -> ``("sale", "Lịch hôm nay")``."""
    match = _LABEL.match(name or "")
    if not match:
        return "", (name or "").strip()
    return match[1].strip().lower(), match[2].strip() or match[1].strip()


def is_command(text: str) -> bool:
    """Router call: is this message asking for the schedule card?"""
    return unicodedata.normalize("NFC", text or "").strip().lower().rstrip(".!?") in KEYWORDS


def is_admin(state, app, open_id: str) -> bool:
    email = str(state.sender_profile(open_id, app).get("email") or "").lower()
    return bool(email) and email in state.crm_admins()


# ---------------------------------------------------------------- wording


def _time(ms) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%H:%M %d/%m")


def _days(days: list[int]) -> str:
    days = sorted(set(days), key=lambda d: (d - 1) % 7)  # Monday first
    if len(days) == 7:
        return "hằng ngày"
    first = (days[0] - 1) % 7
    if len(days) > 2 and [(d - 1) % 7 for d in days] == list(range(first, first + len(days))):
        return f"{_DAYS[days[0]]}–{_DAYS[days[-1]]}"
    return ", ".join(_DAYS[d] for d in days)


def _cron_days(field: str) -> list[int]:
    def one(value: str) -> int:
        return _CRON_DAYS[value.upper()] if value.upper() in _CRON_DAYS else int(value) % 7

    if field == "*":
        return list(range(7))
    out: list[int] = []
    for part in field.split(","):
        first, _, last = part.partition("-")
        a, b = one(first), one(last or first)
        out += [(a + i) % 7 for i in range((b - a) % 7 + 1)]
    return out


def when(schedule: dict) -> str:
    """An OpenMausBot schedule in Vietnamese; an unusual cron stays as written."""
    kind = schedule.get("type")
    if kind == "cron":
        expression = str(schedule.get("expression") or "")
        try:
            minute, hour, day, month, weekday = expression.split()
            if day == month == "*":
                return f"{int(hour):02d}:{int(minute):02d} {_days(_cron_days(weekday))}"
        except ValueError:
            pass
        return f"theo cron `{expression}`"
    if kind == "daily":
        return f"{schedule.get('time')} {_days(schedule.get('weekdays') or list(range(7)))}"
    if kind == "interval":
        return f"mỗi {schedule.get('everyMinutes')} phút"
    if kind == "once":
        return f"một lần, {_time(schedule['at'])}"
    return str(kind or "không rõ giờ")


def _last(run: dict | None) -> str:
    if run is None:
        return "chưa chạy trong 7 ngày qua"
    status, at = run.get("status"), _time(run["scheduledFor"])
    if status == "completed":
        quiet = (run.get("report") or {}).get("state") == "quiet"
        return f"✅ {at}" + (", không có gì mới" if quiet else "")
    if status == "cancelled":
        return f"{at}, đã huỷ"
    if status == "waiting":
        return f"⚠️ {at}, đang chờ trả lời trong OpenMausBot"
    if status in ENDED:
        return f"❌ {at}, {'bỏ lỡ' if status == 'missed' else 'lỗi'}"
    return f"⏳ {at}, đang chạy"


# ---------------------------------------------------------------- the card


def _read(state) -> tuple[list[dict], dict[str, dict]]:
    """The CRM bot's schedules, and the latest run of each."""
    cfg = state.config
    bot = openmausbot.bot_id(cfg.openmausbot_webhook_credential, cfg.crm_bot_name)
    routines, runs = openmausbot.fetch_routines(
        cfg.openmausbot_api_base, cfg.openmausbot_api_token, since=time.time() - HISTORY_SECONDS
    )
    latest: dict[str, dict] = {}
    for run in sorted(runs, key=lambda r: r.get("scheduledFor") or 0):
        latest[run.get("routineId")] = run

    def over(schedule: dict) -> bool:
        return schedule.get("type") == "once" and (schedule.get("at") or 0) < time.time() * 1000

    mine = [
        r for r in routines if r.get("botId") == bot and not over(r.get("schedule") or {})
    ]
    return mine, latest


def _card(state, *, chat_id: str, manage: bool, everything: bool, note: str = "") -> dict:
    routines, latest = _read(state)
    chats = state.config.schedule_chats
    shown = []
    for routine in routines:
        label, title = split_name(routine.get("name") or "")
        if label in chats or everything:
            shown.append((label not in chats, title.lower(), label, title, routine))
    shown.sort(key=lambda item: item[:2])
    elements: list[dict] = []
    for unposted, _, label, title, routine in shown[:MAX_LISTED]:
        on = bool(routine.get("enabled"))
        schedule = when(routine.get("schedule") or {})
        if not on:
            schedule += " · ⏸ **đang tạm dừng**"
        elif routine.get("nextRunAt"):
            schedule += f" · lần tới {_time(routine['nextRunAt'])}"
        where = "không đăng lên Lark" if unposted else f"nhóm {label}"
        last = _last(latest.get(routine["id"]))
        elements.append(
            lark_cards._md_element(f"**{title}** · {where}\n{schedule}\nLần gần nhất: {last}")
        )
        if manage:
            value = {
                "chat_id": chat_id, "routine": routine["id"], "card": "list", "all": everything,
            }
            toggle = ("Tạm dừng", "schedule_pause") if on else ("Bật lại", "schedule_resume")
            buttons = [("Chạy ngay", "schedule_run"), toggle]
            elements.append(
                lark_cards.button_row([(text, {**value, "action": name}) for text, name in buttons])
            )
    if not shown:
        elements.append(lark_cards._md_element(EMPTY_TEXT))
    if len(shown) > MAX_LISTED:
        more = f"… và {len(shown) - MAX_LISTED} lịch khác, xem trong OpenMausBot."
        elements.append(lark_cards._md_element(more))
    if note:
        elements.append(lark_cards._md_element(note))
    return lark_cards.card(elements, header=f"Lịch tự chạy của {state.config.crm_bot_name}")


def send_list(state, app, *, chat_id: str, chat_type: str, message_id: str, open_id: str) -> None:
    """Service call: answer «lịch của bot»."""
    try:
        manage = is_admin(state, app, open_id)
        doc = _card(state, chat_id=chat_id, manage=manage, everything=manage and chat_type == "p2p")
    except Exception as exc:  # noqa: BLE001 — the person gets an answer either way
        logger.warning("schedule list failed: %s", str(exc)[:200])
        _say(app, chat_id, message_id, UNAVAILABLE_TEXT)
        return
    sent = platform_io.send_or_reply_card(
        app.app_id, app.app_secret, chat_id=chat_id, card=doc, message_id=message_id
    )
    state.log_event(decision="schedule_list", admin=manage, sent=bool(sent))


def _say(app, chat_id: str, message_id: str, text: str) -> None:
    platform_io.send_or_reply_text(
        app.app_id, app.app_secret, chat_id=chat_id, message_id=message_id, text=text
    )


# ---------------------------------------------------------------- buttons


def handle_tap(
    state, app, *, action: str, value: dict, card_message_id: str, chat_id: str, open_id: str
) -> None:
    """Service call: run now / pause / resume, from the list or from an alert."""
    if not state.config.schedule_chats or app is not state.crm_app:
        return
    if not is_admin(state, app, open_id):
        state.log_event(decision="schedule_not_admin", action=action)
        if state.rate_limiter.allow_refusal(state.rate_key(app, open_id)):
            _say(app, chat_id, card_message_id, NOT_ADMIN_TEXT)
        return
    routine_id = str(value.get("routine") or "")
    profile = state.sender_profile(open_id, app)
    who = profile.get("name") or profile.get("email")
    try:
        note = _apply(state, action, routine_id, who)
    except Exception as exc:  # noqa: BLE001 — the card keeps its buttons for another try
        logger.warning("schedule %s failed: %s", action, str(exc)[:200])
        text = f"Chưa {ACTIONS[action]} được lịch. Bạn thử lại sau ít phút nhé."
        _say(app, chat_id, card_message_id, text)
        return
    state.log_event(decision=action, routine=routine_id)
    state.conversations.feedback(
        "button", value=f"{action} {routine_id}", message_id=card_message_id,
        bot=app.fixed_bot, app=app.name, chat_id=chat_id,
        user_open_id=open_id, user_email=profile.get("email") or "",
    )
    if value.get("card") == "alert":
        crm_actions._patch(state, app, card_message_id, note)
        return
    try:
        doc = _card(
            state, chat_id=chat_id, manage=True, everything=bool(value.get("all")), note=note
        )
    except Exception as exc:  # noqa: BLE001 — done already; only the card is out of date
        logger.warning("schedule card not refreshed: %s", str(exc)[:200])
        _say(app, chat_id, card_message_id, note)
        return
    platform_io.patch_card(app.app_id, app.app_secret, message_id=card_message_id, card=doc)


def _apply(state, action: str, routine_id: str, who: str) -> str:
    """Do it -> the line shown on the card. Only the CRM bot's own schedules."""
    cfg = state.config
    base, token = cfg.openmausbot_api_base, cfg.openmausbot_api_token
    now = _time(time.time() * 1000)
    with _run_lock:
        routines, latest = _read(state)
        routine = next((r for r in routines if r["id"] == routine_id), None)
        if routine is None:
            return "Lịch này không còn nữa."
        label, title = split_name(routine.get("name") or "")
        if action != "schedule_run":
            on = action == "schedule_resume"
            openmausbot.set_routine_enabled(base, token, routine_id, on)
            return f"{'▶️' if on else '⏸'} {who} đã {ACTIONS[action]} **{title}** lúc {now}."
        run = latest.get(routine_id) or {}
        just_now = time.time() - (run.get("scheduledFor") or 0) / 1000 < DOUBLE_TAP_SECONDS
        if run and (just_now or run.get("status") not in ENDED):
            return f"**{title}** vừa được chạy, bạn chờ kết quả nhé."
        state.schedules.expect_result(routine_id)
        openmausbot.run_routine(base, token, routine_id)
    result = "kết quả xem trong OpenMausBot"
    if label in cfg.schedule_chats:
        result = f"kết quả sẽ đăng vào nhóm {label}"
    return f"⏳ {who} đã chạy **{title}** lúc {now}, {result}."


# ---------------------------------------------------------------- alerts


def alert(state, *, title: str, reason: str, routine_id: str = "") -> bool:
    """Service call: tell every CRM admin in private; True when one was reached."""
    app = state.crm_app
    text = f"**⚠️ Lịch của {state.config.crm_bot_name}: {title}**\n{reason}"

    def buttons(chat_id: str) -> list[tuple[str, dict]]:
        value = {"chat_id": chat_id, "routine": routine_id, "card": "alert"}
        return [
            ("Chạy lại", {**value, "action": "schedule_run"}),
            ("Tạm dừng lịch", {**value, "action": "schedule_pause"}),
        ]

    sent = False
    for email in state.crm_admins():
        if routine_id:
            done = crm_actions._send_card_with_buttons(state, app, email, text, buttons)
        else:
            card = lark_cards.card([lark_cards._md_element(text)])
            done = platform_io.send_card_to_email(
                app.app_id, app.app_secret, email=email, card=card
            )
        sent = bool(done) or sent
    state.log_event(decision="schedule_alert", routine=routine_id or "-", sent=sent)
    return sent
