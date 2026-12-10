"""Context a re-dispatched worker task needs (tran 2026-12-10, D + E).

A file request that repeats or continues earlier work ("chạy lại",
"bổ sung") used to reach the worker with only the new sentence: the
worker started from zero, re-searched, and dropped data an earlier run
had already collected. This module builds — from session history only,
no keyword matching — one block the run appends to the `task`
description (HookMiddleware.task_context_block):

* the current local date/time (so time windows like "36 tháng gần
  nhất" are anchored to today, not to whatever the pages say);
* the most relevant earlier turn that dispatched the worker: the turn
  in the same chat thread when the input names one, else the most
  recent worker turn — but only when it is one of the last 2 turns;
  older prior work is left out. Its time, its reply, and its files
  (name, link, content capped);
* a coverage line per file computed by code (``file_coverage``): row
  count, key range, and per-column missing rows, so "what is still
  missing" is quoted from the file, not recalled by the model.

``prior_work_summary`` is the same facts without file content, for the
prompt's history block (status questions answer from it).
"""

from __future__ import annotations

import csv
import io
from datetime import datetime

from runtime.session_history import agent_zone, local_time_label

WORKER_TOOL = "task"
MAX_CONTEXT_FILE_CHARS = 6_000
MAX_MISSING_LABELS = 12
RECENT_PRIOR_TURNS = 2
_INPUT_THREAD_FIELDS = ("root_id", "parent_id", "thread_id", "message_id")


def now_label(now: datetime | None = None) -> str:
    """Current local date/time, e.g. '2026-12-10 14:05 Asia/Saigon'."""
    tz, label = agent_zone()
    when = now.astimezone(tz) if now is not None else datetime.now(tz)
    return f"{when.strftime('%Y-%m-%d %H:%M')} {label}"


def _input_thread_keys(input_data) -> set[str]:
    if not isinstance(input_data, dict):
        return set()
    return {
        str(input_data[f])
        for f in _INPUT_THREAD_FIELDS
        if isinstance(input_data.get(f), str) and input_data.get(f)
    }


def _prior_turn_is_recent(turns: list[dict], turn: dict | None) -> bool:
    """True when turn is one of the last RECENT_PRIOR_TURNS turns (recency gate)."""
    if turn is None or not turns:
        return False
    return any(
        t is turn or t.get("execution_id") == turn.get("execution_id")
        for t in turns[-RECENT_PRIOR_TURNS:]
    )


def prior_worker_turn(turns: list[dict], input_data=None) -> dict | None:
    """The earlier turn whose worker result this run should build on.

    Worker turns are those whose recorded actions include `task`.
    A worker turn in the same chat thread as this input wins; else the
    most recent worker turn. None when the session never ran the worker.
    """
    worker_turns = [
        t for t in (turns or []) if WORKER_TOOL in (t.get("actions") or [])
    ]
    if not worker_turns:
        return None
    keys = _input_thread_keys(input_data)
    if keys:
        for turn in reversed(worker_turns):
            if keys & set(turn.get("thread_keys") or []):
                return turn
    return worker_turns[-1]


def _ranges(labels: list[str], positions: list[int]) -> list[str]:
    """Consecutive row positions collapsed into 'first..last' spans."""
    spans: list[str] = []
    start = prev = None
    for pos in positions:
        if start is None:
            start = prev = pos
            continue
        if pos == prev + 1:
            prev = pos
            continue
        spans.append(labels[start] if start == prev else f"{labels[start]}..{labels[prev]}")
        start = prev = pos
    if start is not None:
        spans.append(labels[start] if start == prev else f"{labels[start]}..{labels[prev]}")
    return spans


def file_coverage(content: str, name: str = "") -> str | None:
    """Coverage of a delimited table, computed from its content.

    The first column is the row key (a date, a month, an id — any
    value). Returns e.g. ``"36 dòng (2023-12..2026-11); cột sjc: có
    12/36, thiếu 2023-12..2025-11"``. None when the content is not a
    table (fewer than two columns or no data rows).
    """
    if not isinstance(content, str) or not content.strip():
        return None
    sample = content[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(content), dialect) if any(c.strip() for c in r)]
    if len(rows) < 2 or len(rows[0]) < 2:
        return None
    header, data = rows[0], rows[1:]
    labels = [(r[0].strip() if r else "") or f"#{i + 1}" for i, r in enumerate(data)]
    parts = [f"{len(data)} dòng ({labels[0]}..{labels[-1]})"]
    for col, col_name in enumerate(header[1:], start=1):
        missing = [
            i for i, r in enumerate(data) if col >= len(r) or not r[col].strip()
        ]
        have = len(data) - len(missing)
        label = col_name.strip() or f"cột {col + 1}"
        if not missing:
            parts.append(f"cột {label}: đủ {have}/{len(data)}")
            continue
        spans = _ranges(labels, missing)
        shown = ", ".join(spans[:MAX_MISSING_LABELS])
        if len(spans) > MAX_MISSING_LABELS:
            shown += f", … (+{len(spans) - MAX_MISSING_LABELS} khoảng)"
        parts.append(f"cột {label}: có {have}/{len(data)}, thiếu {shown}")
    return "; ".join(parts)


def _file_line(entry: dict) -> str:
    name = entry.get("name") or entry.get("filename") or entry.get("path") or "file"
    bits = [str(name)]
    if entry.get("size"):
        bits.append(f"{entry['size']} byte")
    if entry.get("url"):
        bits.append(str(entry["url"]))
    elif entry.get("minio_key"):
        bits.append(f"minio_key {entry['minio_key']}")
    else:
        bits.append("chưa có link MinIO")
    return " · ".join(bits)


def _turn_header(turn: dict) -> str:
    when = local_time_label(turn.get("created_at")) or "không rõ giờ"
    return f"{turn.get('execution_id') or '?'} ({turn.get('status') or '?'}) lúc {when}"


def _entry_coverage(entry: dict) -> str | None:
    """Coverage of a stored turn file: the full-content value when the
    turn was summarized after the fix, else the stored (possibly
    truncated) content, marked partial so it is not read as fact."""
    stored = entry.get("coverage")
    if stored:
        return str(stored)
    content = entry.get("content") or ""
    coverage = file_coverage(content, str(entry.get("name") or ""))
    if not coverage:
        return None
    if entry.get("content_truncated"):
        return f"{coverage} (chỉ tính trên phần đầu đã lưu — file còn dài hơn)"
    return coverage


def prior_work_summary(turns: list[dict], input_data=None) -> str | None:
    """Facts of the earlier worker turn for the prompt (no file content)."""
    turn = prior_worker_turn(turns, input_data)
    if turn is None:
        return None
    lines = [
        "Lần chạy worker gần nhất liên quan (dữ liệu đã lưu — chưa kiểm tra "
        "lại; khi trả lời từ đây phải ghi 'theo lần chạy gần nhất lúc "
        "HH:MM, chưa kiểm tra lại'):",
        f"- Lần chạy: {_turn_header(turn)}",
    ]
    if turn.get("summary"):
        lines.append(f"- Bot đã trả lời: {turn['summary']}")
    files = turn.get("files") or []
    if not files:
        lines.append("- File: không có file nào được lưu ở lần chạy này.")
    for entry in files:
        lines.append(f"- File: {_file_line(entry)}")
        coverage = _entry_coverage(entry)
        if coverage:
            lines.append(f"  Độ phủ (tính từ nội dung file): {coverage}")
    return "\n".join(lines)


def task_context_block(
    turns: list[dict], input_data=None, *, now: datetime | None = None
) -> str:
    """The block appended to every `task` description of this run."""
    lines = [
        "[Bối cảnh do runtime thêm]",
        f"Thời điểm hiện tại: {now_label(now)}. Khoảng thời gian tương đối "
        "(vd 'N tháng gần nhất') tính lùi từ ngày này; nếu không làm được "
        "thì nêu rõ lý do trong summary.",
    ]
    turn = prior_worker_turn(turns, input_data)
    # Prior work only when recent — older turns stay out of the prompt.
    if turn is not None and not _prior_turn_is_recent(turns, turn):
        turn = None
    if turn is not None:
        lines.append(
            "Kết quả worker lần trước trong session này (giữ lại dữ liệu đã "
            "có, chỉ bổ sung phần thiếu; không bỏ số liệu đã thu thập):"
        )
        lines.append(f"- Lần chạy: {_turn_header(turn)}")
        if turn.get("summary"):
            lines.append(f"- Bot đã trả lời: {turn['summary']}")
        for entry in turn.get("files") or []:
            lines.append(f"- File: {_file_line(entry)}")
            content = entry.get("content") or ""
            coverage = _entry_coverage(entry)
            if coverage:
                lines.append(f"  Độ phủ (tính từ nội dung file): {coverage}")
            if content:
                cut = content[:MAX_CONTEXT_FILE_CHARS]
                more = "\n…(cắt bớt)" if len(content) > len(cut) or entry.get("content_truncated") else ""
                lines.append(f"  Nội dung:\n```\n{cut}{more}\n```")
    return "\n".join(lines)
