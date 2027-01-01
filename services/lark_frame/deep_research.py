"""Web research for a runtime bot: minutes of work, so it runs on the worker.

``LARK_RESEARCH_MISSION`` names the mission (seeds/missions/lark_research.yaml);
empty = off. The bot agrees on a topic with the user and ends its answer with
``[[NGHIEN_CUU: topic]]``. The frame starts the mission, tells the user, waits
on a thread of its own, and brings the report back to the same chat: a summary
and a Lark Doc of the asker's, or the whole report when the Doc fails.

Only the topic leaves the chat. Running jobs are kept in Redis, so a restarted
frame still delivers them (at worst one report twice, never none).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time

from services.lark_frame import platform as platform_io
from services.lark_frame import reply_delivery
from services.lark_frame.mcp_client import McpClient

logger = logging.getLogger(__name__)

JOBS_KEY = "lark:research:jobs"
MAX_TOPIC_CHARS = 500  # platform limit of one input field
POLL_SECONDS = 5.0
# Not started by then: the worker is down or busy. Not finished: it is stuck.
MAX_QUEUED_SECONDS = 10 * 60
MAX_RUN_SECONDS = 45 * 60
MAX_SUMMARY_SOURCES = 8

GUIDANCE = (
    "Nghiên cứu web: khi người dùng muốn tìm hiểu kỹ, so sánh hoặc làm báo cáo bằng thông tin "
    "công khai trên mạng (thị trường, quy định, công nghệ, đối thủ…), trả lời bằng đúng một dòng "
    "[[NGHIEN_CUU: đề bài]] và không viết gì thêm: hệ thống báo người dùng, tìm nhiều nguồn trong "
    "vài phút rồi gửi báo cáo có trích nguồn vào đây. Đề bài dưới 450 ký tự, tự đủ nghĩa: hỏi gì, "
    "phạm vi, mốc thời gian, tiêu chí so sánh. Yêu cầu còn mơ hồ thì hỏi lại một câu trước. Đề "
    "bài được gửi ra ngoài công ty: không đưa vào đó tên khách hàng, số liệu nội bộ hay nội dung "
    "lấy từ file, tin nhắn, task, Base. Không dùng cho câu trả lời ngay được hoặc tìm web một "
    "lượt là đủ, việc nội bộ hay việc CRM."
)
STARTED_TEXT = (
    "Mình bắt đầu nghiên cứu: {topic}\nThường mất 2–5 phút. Xong mình gửi báo cáo vào đây, "
    "trong lúc chờ bạn cứ hỏi việc khác."
)
BUSY_TEXT = (
    "Mình đang làm một nghiên cứu cho bạn ({topic}). Xong bài đó bạn nhắn lại giúp mình nhé."
)
START_FAILED_TEXT = "Mình chưa bắt đầu nghiên cứu được lúc này, bạn thử lại sau ít phút nhé."
FAILED_TEXT = (
    "Mình chưa làm xong nghiên cứu «{topic}»: {reason}. Bạn có thể nhắn lại đề bài để mình thử lại."
)
NO_SOURCE_REASON = "không tìm được nguồn dùng được trên web"
BROKEN_REASON = "hệ thống gặp lỗi giữa chừng"
LATE_REASON = "hệ thống đang bận hoặc xử lý quá lâu"

_jobs: dict[str, dict] = {}  # without Redis
_lock = threading.Lock()


def enabled(state, bot: str | None) -> bool:
    """Router call: may this bot start a research?"""
    return bool(state.config.research_mission) and bot in state.config.runtime_bots


def _short(topic: str) -> str:
    return topic if len(topic) <= 100 else topic[:100].rsplit(" ", 1)[0] + "…"


def _redis(state):
    return getattr(state.seen, "_redis", None)


def _load(state) -> dict[str, dict]:
    client = _redis(state)
    if client is not None:
        try:
            raw = client.hgetall(JOBS_KEY)
            return {
                (k.decode() if isinstance(k, bytes) else k): json.loads(v) for k, v in raw.items()
            }
        except Exception as exc:  # noqa: BLE001 — this process still knows its own jobs
            logger.warning("research jobs not readable: %s", exc)
    return dict(_jobs)


def _save(state, execution_id: str, job: dict | None) -> None:
    if job is None:
        _jobs.pop(execution_id, None)
    else:
        _jobs[execution_id] = job
    client = _redis(state)
    if client is None:
        return
    try:
        if job is None:
            client.hdel(JOBS_KEY, execution_id)
        else:
            client.hset(JOBS_KEY, execution_id, json.dumps(job, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001 — lost only if the frame restarts now
        logger.warning("research job %s not stored: %s", execution_id, exc)


def start(state, app, *, topic: str, asker: str, **where) -> str:
    """Service call: start a research; returns what to tell the user.

    ``asker`` is the person's open_id. ``where``: chat_id, message_id, bot,
    session_id, email, name, in_thread."""
    cfg = state.config
    if len(topic) > MAX_TOPIC_CHARS:
        topic = topic[:MAX_TOPIC_CHARS].rsplit(" ", 1)[0]
    message_id = where.get("message_id") or ""
    with _lock:  # one per person, also when they ask in two chats at once
        for job in _load(state).values():
            if asker and job.get("asker") == asker and job.get("app") == app.name:
                state.log_event(event_id=message_id, decision="research_busy")
                return BUSY_TEXT.format(topic=_short(job["topic"]))
        try:
            run = platform_io.enqueue(
                cfg.platform_base_url, cfg.platform_api_key, mission_id=cfg.research_mission,
                input_data={"topic": topic}, session_id=None, user_id=None,
            )
            execution_id = str(run["execution_id"])
        except Exception as exc:  # noqa: BLE001 — the user is told
            state.log_event(
                event_id=message_id, decision="research_start_failed", error=str(exc)[:200]
            )
            if cfg.friendly_errors:
                state.ops.alert(state, "research_start_failed", str(exc))
            return START_FAILED_TEXT
        job = {"app": app.name, "asker": asker, "topic": topic, "started_at": time.time(), **where}
        _save(state, execution_id, job)
    state.log_event(event_id=message_id, decision="research_started", run_id=execution_id)
    _watch(state, execution_id, job)
    return STARTED_TEXT.format(topic=topic)


def resume(state) -> None:
    """Service call, at startup: wait again for what was running before."""
    if not state.config.research_mission:
        return
    for execution_id, job in _load(state).items():
        state.log_event(
            event_id=job.get("message_id"), decision="research_resumed", run_id=execution_id
        )
        _watch(state, execution_id, job)


def _watch(state, execution_id: str, job: dict) -> None:
    threading.Thread(
        target=_run, args=(state, execution_id, job), daemon=True, name=f"research-{execution_id}"
    ).start()


def _run(state, execution_id: str, job: dict) -> None:
    try:
        output, reason = _wait(state, execution_id, job)
        _deliver(state, execution_id, job, output, reason)
    except Exception:  # noqa: BLE001 — a thread has nobody to raise to
        logger.exception("research %s was not delivered", execution_id)
    finally:
        _save(state, execution_id, None)


def _wait(state, execution_id: str, job: dict) -> tuple[dict, str]:
    """(result output, "") once finished, or ({}, why there is none)."""
    cfg = state.config
    base = (cfg.platform_base_url, cfg.platform_api_key)
    while True:
        time.sleep(POLL_SECONDS)  # first, so "started" reaches the chat before any result
        waited = time.time() - float(job["started_at"])
        status = ""
        try:
            run = platform_io.execution(*base, execution_id)
            status = run.get("status") or ""
            if status == "SUCCEEDED":
                return platform_io.execution(*base, execution_id, "result")["output"], ""
            if status in ("FAILED", "CANCELLED"):
                error = str(run.get("error") or status)
                state.log_event(decision="research_failed", run_id=execution_id, error=error[:200])
                if "no usable source" in error and "source:" not in error:
                    return {}, NO_SOURCE_REASON
                if cfg.friendly_errors:
                    state.ops.alert(state, "research_failed", f"run={execution_id} {error}")
                return {}, BROKEN_REASON
        except platform_io.PlatformError as exc:
            if exc.status == 404:
                return {}, BROKEN_REASON
            logger.warning("research %s: status unknown, asking again: %s", execution_id, exc)
        if waited > (MAX_QUEUED_SECONDS if status == "QUEUED" else MAX_RUN_SECONDS):
            state.log_event(decision="research_timeout", run_id=execution_id, status=status)
            if cfg.friendly_errors:
                state.ops.alert(state, "research_timeout", f"run={execution_id} status={status}")
            try:
                platform_io.cancel_execution(*base, execution_id)
            except platform_io.PlatformError as exc:
                logger.warning("research %s not cancelled: %s", execution_id, exc)
            return {}, LATE_REASON


def _plain(text: str) -> str:
    """Web text must not reach the ``[[…]]`` directives of a bot answer."""
    return re.sub(r"\[{2,}", "[", re.sub(r"\]{2,}", "]", text or ""))


def _create_doc(state, job: dict, report: str) -> str:
    """URL of a Lark Doc in the asker's folder, "" when it cannot be made."""
    cfg = state.config
    if not cfg.files_mcp_url or "@" not in (job.get("email") or ""):
        return ""
    try:
        client = McpClient(
            cfg.files_mcp_url, headers={"Authorization": f"Bearer {cfg.files_mcp_token}"}
        )
        made = client.call(
            "upload_file_for_download",
            {"path": "nghien-cuu.md", "content": report, "as_doc": True,
             "folder": "personal", "email": job["email"]},
        )
        if made.get("url"):
            return str(made["url"])
        error = str(made.get("error") or "no url")
    except Exception as exc:  # noqa: BLE001 — the report goes to the chat instead
        error = str(exc)
    logger.warning("research report: no Lark Doc: %s", error)
    state.log_event(decision="research_doc_failed", error=error[:200])
    return ""


def _message(state, job: dict, output: dict) -> tuple[str, str]:
    """(chat message, what the bot should remember of it)."""
    report = _plain(output.get("report"))
    url = _create_doc(state, job, report)
    if not url:
        return report, report[:4000]
    summary = _plain(output.get("summary"))
    cited = {int(n) for n in re.findall(r"\[(\d{1,3})\]", summary)}
    sources = [s for s in output.get("sources") or [] if s.get("n") in cited]
    lines = [f"**{_plain(output.get('title'))}**", "", summary, "", f"[Mở báo cáo đầy đủ]({url})"]
    if sources:
        lines += ["", "Nguồn của phần tóm tắt:"]
        lines += [
            f"- [{s['n']}] {_plain(s.get('title')) or s['url']}: {s['url']}"
            for s in sources[:MAX_SUMMARY_SOURCES]
        ]
        if len(sources) > MAX_SUMMARY_SOURCES:
            lines.append("- Các nguồn còn lại nằm cuối báo cáo.")
    return "\n".join(lines), f"{summary}\nBáo cáo đầy đủ (Lark Docs): {url}"


def _deliver(state, execution_id: str, job: dict, output: dict, reason: str) -> None:
    app = next((a for a in state.apps if a.name == job["app"]), state.default_app)
    where = {"chat_id": job["chat_id"], "message_id": job.get("message_id") or ""}
    memory = ""
    with platform_io.capture_sent() as sent:
        if output.get("report"):
            text, memory = _message(state, job, output)
            ok = reply_delivery.deliver_reply(
                state, app, output=text, bot=job["bot"], in_thread=job.get("in_thread", True),
                **where,
            )
        else:
            text = FAILED_TEXT.format(topic=_short(job["topic"]), reason=reason or BROKEN_REASON)
            ok = platform_io.send_or_reply_text(
                app.app_id, app.app_secret, text=text, in_thread=job.get("in_thread", True), **where
            )
    state.log_event(
        event_id=where["message_id"], run_id=execution_id, sources=len(output.get("sources") or []),
        decision="research_delivered" if ok else "research_reply_failed",
        cost_usd=output.get("cost_usd"), seconds=int(time.time() - float(job["started_at"])),
    )
    question = f"[Kết quả nghiên cứu] {job['topic']}"
    with state.history.lock(job["bot"], job["session_id"]):
        state.history.store(
            job["bot"], job["session_id"], sender=job.get("name") or "", text=question,
            reply=memory or text,
        )
    state.conversations.record(
        bot=job["bot"], app=app.name, event="research", question=question, answer=text,
        status="replied" if ok and memory else "research_failed" if ok else "reply_failed",
        user_open_id=job.get("asker"), user_email=job.get("email"), user_name=job.get("name"),
        run_id=execution_id, reply_message_ids=sent,
        latency_ms=int((time.time() - float(job["started_at"])) * 1000),
        # The log keeps one row per message id, and the question's is taken.
        chat_id=job["chat_id"], message_id=execution_id,
    )
