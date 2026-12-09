"""MissionRuntime — one resolved instance of a mission for one session.

Phase 1 (2026-12-08, mission_runtime tiền đề + pha 1): this module
gathers the pieces ``deep_agent_node`` today resolves scattered across
five places (``runtime/mission_graph.py:562`` — mission dict, agent
version, skills/tools, effective harness, session/thread) into one
object, ``resolve_mission_runtime(mission_id, session_id, input)``.

The mission graph is NOT changed in phase 1 (D4): ``deep_agent_node``
still resolves its pieces inline, and this function is used by the
router's ``resolve_mission`` node. The two resolve paths will converge
in a later phase; until then the router-side runtime is the record of
what was determined, carried in ``execution_input["mission_runtime"]``
(F3 v1: execution_input only, no new DB table).

Shape (docs/mission-runtime.md):
``MissionRuntime`` = mission dict snapshot (9 keys via
``mission_to_dict``) + effective harness + agent version + skills/tools
loaded (router catalog summary) + session + thread + todo placeholder.
``thread_id`` is per-session (``f"{session_id}:{mission_id}"``) — the
target shape for continuing a session. NOTE: ``deep_agent_node`` still
uses ``thread_id = execution_id`` today, so the checkpointer/history
still key off one execution, not the runtime; that divergence is
recorded here and in docs/mission-runtime.md, and closes only when the
graph adopts the runtime object.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Key under which the resolved runtime rides in execution_input (F3 v1).
MISSION_RUNTIME_INPUT_KEY = "mission_runtime"


@dataclass
class MissionRuntime:
    """A mission resolved into a runnable instance for one session."""

    mission_id: str
    session_id: str
    mission: dict  # mission_to_dict snapshot (9 keys)
    thread_id: str  # per-session thread: f"{session_id}:{mission_id}"
    harness: object | None = None  # effective_harness(...) or None
    agent_version: dict | None = None  # {"version", "model", "allowed_tools"}
    skills: list[dict] = field(default_factory=list)  # catalog skills
    flows: list[dict] = field(default_factory=list)  # catalog flows
    mode_map: dict[str, str] = field(default_factory=dict)
    todos: list[dict] = field(default_factory=list)  # placeholder (pha 3)
    source: str = "classify"  # mode | binding | card | flush | classify
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-safe snapshot for ``execution_input`` (F3 v1)."""
        harness = self.harness
        return {
            "mission_id": self.mission_id,
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "mission": dict(self.mission),
            "agent_version": dict(self.agent_version) if self.agent_version else None,
            "skills": [s.get("name") for s in self.skills],
            "flows": [f.get("id") for f in self.flows],
            "mode_map": dict(self.mode_map),
            "todos": list(self.todos),
            "source": self.source,
            "harness_summary": _harness_summary(harness),
            "notes": list(self.notes),
        }

    @classmethod
    def from_db_row(cls, row, todos: list[dict] | None = None) -> "MissionRuntime":
        """Hydrate a runtime from its DB row (F3, phase 3).

        ``row`` is a ``MissionRuntimeRow``; ``todos`` are todo dicts
        (``{"content", "status", ...}``) already loaded for it. The
        mission dict snapshot is NOT stored on the row — the caller
        passes the live mission dict when it has one (the graph
        already holds it); otherwise the snapshot carries only the id
        and the runtime is still determined (identity + todos), which
        is all the gates need.
        """
        return cls(
            mission_id=row.mission_id,
            session_id=row.session_id,
            mission={"mission_id": row.mission_id},
            thread_id=row.thread_id or f"{row.session_id}:{row.mission_id}",
            harness=None,
            agent_version=None,
            skills=[],
            flows=[],
            mode_map={},
            todos=list(todos or []),
            source=row.source or "classify",
            notes=[],
        )

    @classmethod
    def from_dict(cls, data: dict) -> "MissionRuntime":
        """Rehydrate a runtime carried in ``execution_input``."""
        mission = data.get("mission") or {}
        return cls(
            mission_id=data.get("mission_id") or mission.get("mission_id") or "",
            session_id=data.get("session_id") or "",
            mission=dict(mission),
            thread_id=data.get("thread_id") or "",
            harness=None,  # harness is re-resolved fresh, never trusted
            agent_version=data.get("agent_version"),
            skills=[{"name": name} for name in (data.get("skills") or [])],
            flows=[{"id": flow_id} for flow_id in (data.get("flows") or [])],
            mode_map=dict(data.get("mode_map") or {}),
            todos=list(data.get("todos") or []),
            source=data.get("source") or "classify",
            notes=list(data.get("notes") or []),
        )


# --- Phase 3: todo helpers (pure — shared by the router's write_plan,
# the service's persist path and the flow's todo block) ----------------
#
# The DB row is the source of truth; these functions only shape todo
# data. They never touch the DB, so the gates (which stay sync and
# input-based) and the async service can both use them.

TODO_AGENT_STATUSES = frozenset({"pending", "in_progress", "completed"})

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_todo_content(content: object) -> str:
    """One line, single spaces, no surrounding whitespace."""
    if not isinstance(content, str):
        return ""
    return _WHITESPACE_RE.sub(" ", content).strip()


def todo_content_hash(content: str) -> str:
    """Dedupe key for one todo inside one runtime (F12 merge rule)."""
    return hashlib.sha256(normalize_todo_content(content).encode("utf-8")).hexdigest()[:16]


def normalize_agent_todos(todos: object) -> list[dict]:
    """Validate an agent's final todo list into [{content, status}].

    Accepts the ``write_todos`` shape (list of {content, status});
    anything malformed (not a list, empty content, unknown status)
    is dropped — a model slip never writes a bad row. Statuses outside
    pending/in_progress/completed (e.g. a model inventing
    "pending_approval") are coerced to "pending": the agent cannot
    grant itself approval.
    """
    if not isinstance(todos, list):
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for item in todos:
        if not isinstance(item, dict):
            continue
        content = normalize_todo_content(item.get("content"))
        if not content:
            continue
        key = todo_content_hash(content)
        if key in seen:
            continue
        seen.add(key)
        status = str(item.get("status") or "pending")
        if status not in TODO_AGENT_STATUSES:
            status = "pending"
        out.append({"content": content, "status": status})
    return out


def setup_todos_from_mission(mission: dict | None) -> list[str]:
    """The mission's setup todo list (``execution.setup_todos``).

    Lives in the mission YAML (F11 — tran defines missions later);
    seeded onto the runtime row at ensure time. Accepts a list of
    strings or of {"content": ...} dicts; anything else is ignored.
    """
    mission = mission or {}
    raw = (mission.get("execution") or {}).get("setup_todos") or []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            content = normalize_todo_content(item.get("content"))
        else:
            content = normalize_todo_content(item)
        if content and content not in out:
            out.append(content)
    return out


def merge_todos(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Merge two todo lists (F12 — same session, one list).

    Dedup by normalized content (first occurrence wins), keep the
    existing order/priority, append genuinely new items at the end.
    Pure — the phase-5 active-round merge and the HITL persist path
    share it.
    """
    merged: list[dict] = []
    seen: set[str] = set()
    for item in list(existing or []) + list(incoming or []):
        if not isinstance(item, dict):
            continue
        content = normalize_todo_content(item.get("content"))
        if not content:
            continue
        key = todo_content_hash(content)
        if key in seen:
            continue
        seen.add(key)
        merged.append({**item, "content": content})
    return merged


def render_todo_block(todos: list[dict] | None) -> str:
    """The todo block a prompt carries (open todos only).

    Empty when there is nothing open — callers skip the block then.
    One line per todo: ``1. [pending] content``. Completed rows are
    history, not work, so they never render here.
    """
    open_todos = [
        t
        for t in (todos or [])
        if isinstance(t, dict)
        and str(t.get("status") or "pending") in ("pending", "in_progress")
        and normalize_todo_content(t.get("content"))
    ]
    if not open_todos:
        return ""
    lines = ["Todo đang làm (mission runtime — làm theo thứ tự):"]
    for i, todo in enumerate(open_todos, 1):
        status = str(todo.get("status") or "pending")
        lines.append(f"{i}. [{status}] {normalize_todo_content(todo.get('content'))}")
    return "\n".join(lines)


def mission_runtime_todo_max() -> int:
    """The F11 todo cap from config (default 20, never hard-coded)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_todo_max", 20) or 20)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 20


# --- Phase 4: session age (F5), per-generation threads (F8), work
# state (B3 cách (ii)) -------------------------------------------------
#
# "Session age" is the time since the runtime's LAST ACTIVITY
# (``updated_at``), not since its creation: a session the user keeps
# using stays fresh, and only a session idle for longer than
# ``MISSION_RUNTIME_SESSION_MAX_AGE_DAYS`` starts a new runtime. The
# runtime row's ``updated_at`` moves on every touch — a continue
# resolve, a todo sync, a work-state save — so it really measures
# "last time this runtime did anything". ``created_at`` would expire
# a long-lived but still-active session, which is the opposite of
# what F5 wants ("session còn runtime dở thì mặc định tiếp tục").


def session_age_days(updated_at: datetime | None, *, now: datetime | None = None) -> float:
    """Age of a runtime in days, from its last activity.

    ``updated_at`` may be naive (Postgres/SQLite store naive UTC
    datetimes — see ``app/models/base.py::_utcnow``); it is read as
    UTC. ``None`` (a row that predates the timestamp) counts as
    infinitely old, so it never silently continues.
    """
    if updated_at is None:
        return float("inf")
    if now is None:
        now = datetime.now(timezone.utc)
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return max(0.0, (now - updated_at).total_seconds() / 86400.0)


def session_max_age_days() -> float:
    """The F5 session-age limit from config (default 1, never hard-coded)."""
    try:
        from app.config import settings

        return float(getattr(settings, "mission_runtime_session_max_age_days", 1) or 1)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 1.0


def session_is_stale(
    updated_at: datetime | None,
    *,
    max_age_days: float | None = None,
    now: datetime | None = None,
) -> bool:
    """True when a runtime's session is older than the F5 limit."""
    limit = session_max_age_days() if max_age_days is None else float(max_age_days)
    return session_age_days(updated_at, now=now) > limit


def runtime_thread_id(session_id: str, mission_id: str, generation: int = 1) -> str:
    """The per-session checkpointer thread for one runtime generation.

    Generation 1 keeps the legacy ``{session_id}:{mission_id}`` shape
    (rows created in phase 3 already carry it, and the router's slim
    record uses it). A later generation gets its own thread
    (``{session_id}:{mission_id}:g{n}``) so a new runtime never reads
    the old runtime's checkpoints — the F5 split would otherwise leak
    graph state across generations.
    """
    base = f"{session_id}:{mission_id}"
    try:
        generation = int(generation or 1)
    except (TypeError, ValueError):
        generation = 1
    if generation <= 1:
        return base
    return f"{base}:g{generation}"


def resolve_run_thread_id(
    mission: dict | None,
    state: dict | None,
    input_data: dict | None,
    *,
    explicit_thread_id: str | None = None,
    execution_id: str | None = None,
) -> str:
    """The checkpointer thread for one run (F8, per-session).

    Precedence: an explicitly resolved runtime thread (the worker
    resolved the DB row before the run) wins; else the slim runtime
    record carried in ``execution_input`` (router path); else the
    generation-1 thread derived from (session_id, mission_id). The
    per-execution thread (``thread_id = execution_id``) is gone: two
    executions in one runtime now share one thread, so graph state
    survives across executions of the same runtime.

    Session-less runs (no session_id — direct ``run_mission`` calls,
    evals) keep the per-execution thread: without a session there is
    no runtime to continue, and the derived ``":<mission_id>"``
    thread would be shared by EVERY session-less run of the mission —
    a later run would resume an earlier run's saved state instead of
    running (that is exactly what happened to
    ``test_mission_flow_plus_interrupt_fails_fast`` before this
    guard was added).
    """
    if explicit_thread_id:
        return str(explicit_thread_id)
    carried = get_mission_runtime(input_data)
    if carried is not None and carried.thread_id:
        return carried.thread_id
    state = state or {}
    mission = mission or {}
    session_id = str(state.get("session_id") or "")
    mission_id = str(mission.get("mission_id") or state.get("mission_id") or "")
    if not session_id:
        if execution_id:
            return str(execution_id)
        return runtime_thread_id(session_id, mission_id, 1)
    return runtime_thread_id(session_id, mission_id, 1)


# --- Phase 4: work state (B3 cách (ii)) -------------------------------
#
# The runtime row's ``work_state`` JSON is the single source of truth
# for "what the previous execution left behind": the durable output
# artifacts (MinIO files) and a short summary of the last outcome.
# It is business state, not execution state — the Postgres
# checkpointer (F8) is the parallel mechanism for graph state, and
# the two do not replace each other.
#
# Caps follow the harness-limit pattern (config, never hard-coded):
# at most 10 artifacts (most recent win), the outcome summary is
# truncated, and the whole JSON is capped at
# ``MISSION_RUNTIME_WORK_STATE_MAX_CHARS`` (default 8000) — the
# outcome text shrinks first, then the oldest artifacts drop.

WORK_STATE_MAX_ARTIFACTS = 10
WORK_STATE_MAX_OUTCOME_CHARS = 2000


def work_state_max_chars() -> int:
    """The work-state size cap from config (default 8000)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_work_state_max_chars", 8000) or 8000)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 8000


def normalize_work_state(raw: object) -> dict:
    """Validate a stored work_state dict into its canonical shape.

    ``{"artifacts": [{minio_key, filename, size, url}], "last_outcome":
    str, "last_execution_id": str}``. Anything malformed is dropped —
    a bad row never breaks a run's load.
    """
    if not isinstance(raw, dict):
        return {"artifacts": [], "last_outcome": "", "last_execution_id": ""}
    artifacts: list[dict] = []
    for item in raw.get("artifacts") or []:
        if not isinstance(item, dict):
            continue
        minio_key = str(item.get("minio_key") or item.get("object_key") or "")
        filename = str(item.get("filename") or item.get("name") or "")
        url = str(item.get("url") or item.get("location") or "")
        if not (minio_key or url or filename):
            continue
        try:
            size = int(item.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        artifacts.append(
            {"minio_key": minio_key, "filename": filename, "size": max(0, size), "url": url}
        )
    outcome = raw.get("last_outcome")
    execution_id = raw.get("last_execution_id")
    return {
        "artifacts": artifacts[-WORK_STATE_MAX_ARTIFACTS:],
        "last_outcome": str(outcome or "")[:WORK_STATE_MAX_OUTCOME_CHARS],
        "last_execution_id": str(execution_id or ""),
    }


def artifact_from_result_file(entry: object) -> dict | None:
    """One durable artifact from a ``result["files"]`` entry.

    Only files that actually reached durable storage count: an entry
    with a MinIO ``object_key`` (the artifact sink stamped it) or a
    URL. Inline-only content (no key, no URL) is already in the
    ``ExecutionResult`` itself, so it is not duplicated here.
    """
    if not isinstance(entry, dict):
        return None
    minio_key = str(entry.get("minio_key") or entry.get("object_key") or entry.get("key") or "")
    url = str(entry.get("url") or entry.get("location") or entry.get("presigned_url") or "")
    filename = str(entry.get("filename") or entry.get("name") or "")
    if not filename and entry.get("path"):
        filename = str(entry["path"]).rsplit("/", 1)[-1]
    if not (minio_key or url):
        return None
    size = entry.get("size")
    if size is None:
        content = entry.get("content")
        size = len(content) if isinstance(content, str) else 0
    try:
        size = int(size)
    except (TypeError, ValueError):
        size = 0
    return {"minio_key": minio_key, "filename": filename, "size": max(0, size), "url": url}


def merge_work_state(
    existing: dict | None,
    *,
    artifacts: list[dict] | None = None,
    last_outcome: str | None = None,
    last_execution_id: str | None = None,
    max_chars: int | None = None,
) -> dict:
    """Merge one execution's leftovers into the stored work state.

    New artifacts append (dedup by ``minio_key``/URL, most recent
    win, capped at 10); a new outcome replaces the old one; the
    execution id is stamped. The total JSON is then capped at
    ``max_chars`` (config default): the outcome text shrinks first,
    then the oldest artifacts drop — the newest work is always the
    last thing cut.
    """
    state = normalize_work_state(existing)
    seen: dict[str, dict] = {}
    for item in state["artifacts"]:
        seen[item.get("minio_key") or item.get("url") or item.get("filename")] = item
    for item in artifacts or []:
        normalized = artifact_from_result_file(item)
        if normalized is None:
            continue
        key = normalized.get("minio_key") or normalized.get("url") or normalized.get("filename")
        seen[key] = normalized
    state["artifacts"] = list(seen.values())[-WORK_STATE_MAX_ARTIFACTS:]
    if last_outcome is not None:
        state["last_outcome"] = str(last_outcome)[:WORK_STATE_MAX_OUTCOME_CHARS]
    if last_execution_id is not None:
        state["last_execution_id"] = str(last_execution_id)
    cap = work_state_max_chars() if max_chars is None else int(max_chars)
    while len(json.dumps(state, ensure_ascii=False)) > cap and (
        state["artifacts"] or state["last_outcome"]
    ):
        if state["last_outcome"]:
            # Halve the outcome first — artifacts are the durable
            # pointers, the prose is the expendable part.
            state["last_outcome"] = state["last_outcome"][: max(0, len(state["last_outcome"]) // 2)]
            if not state["last_outcome"]:
                continue
        else:
            state["artifacts"] = state["artifacts"][1:]
    return state


MISSIONS_RUNTIME_MISSION_ID = "missions_runtime_mission"


def render_base_config_block(mission: dict | None) -> str:
    """Lark Base binding for missions_runtime — injected beside history.

    Only ``missions_runtime_mission`` carries ``execution.base_config``
    in YAML; other missions get an empty block.
    """
    if not mission or mission.get("mission_id") != MISSIONS_RUNTIME_MISSION_ID:
        return ""
    base_config = (mission.get("execution") or {}).get("base_config")
    if not isinstance(base_config, dict) or not base_config:
        return ""
    app_token = base_config.get("app_token") or ""
    table_name = base_config.get("primary_table_name") or ""
    tz = base_config.get("timezone") or ""
    base_url = base_config.get("base_url") or ""
    lines = [
        "Cấu hình Lark Base (mission missions_runtime — dùng cho mọi "
        "lark_list_base_tables / lark_search_base_records):",
    ]
    if app_token:
        lines.append(f"- app_token: {app_token}")
    if table_name:
        lines.append(
            f"- Bảng ưu tiên: {table_name} (resolve table_id qua list tables nếu chưa biết)"
        )
    if tz:
        lines.append(f"- timezone: {tz}")
    if base_url:
        lines.append(f"- base_url: {base_url}")
    lines.append(
        "- Chỉ đọc Base; không tạo/sửa/xóa record. Không đoán app_token."
    )
    return "\n".join(lines)


def render_work_state_block(work_state: dict | None) -> str:
    """The work-state block a prompt carries (previous run's leftovers).

    Empty when there is nothing to continue from — callers skip the
    block then. Renders the last outcome summary first, then the
    durable artifacts (filename + MinIO key/URL) so the agent can
    pick up the files instead of regenerating them. Like the history
    block, this is *context*, not live truth: the agent must re-check
    anything live with a fresh tool call before acting on it.
    """
    state = normalize_work_state(work_state)
    if not state["artifacts"] and not state["last_outcome"]:
        return ""
    lines = ["Việc đang làm dở (mission runtime — tiếp tục từ lần trước):"]
    if state["last_outcome"]:
        lines.append(f"Kết quả lần trước: {state['last_outcome']}")
    for item in state["artifacts"]:
        ref = item.get("minio_key") or item.get("url") or ""
        size = f" ({item['size']} bytes)" if item.get("size") else ""
        lines.append(f"- File: {item.get('filename') or ref}{size} — {ref}")
    return "\n".join(lines)


# --- Phase 5: active mode (F9+F10/F12) ----------------------------------
#
# An active runtime is a beat-driven loop, NOT a ``while True`` in a
# Celery task (a task has a timeout, a visibility timeout, and the
# reaper fails a RUNNING execution stale after 7200s — an infinite
# task would be reaped and restarted from scratch forever). The loop
# is logical: one Celery beat task sweeps every active runtime every
# ``MISSION_RUNTIME_ACTIVE_TICK_MINUTES`` minutes (choice (b) — see
# ``app/services/mission_runtime_service.tick_all_active_runtimes``;
# one Schedule row per runtime was rejected because a Schedule
# dispatches an execution directly and cannot express "skip this
# tick / refresh instead / deactivate", so the tick decision would
# have needed a second mechanism anyway).
#
# One tick, per runtime (see the service for the full order):
# lock (Redis SET NX) -> stale/expired? -> cap reached? -> open todos?
# round : refresh-due? refresh : idle. ``last_tick_at`` moves on
# every tick that looks at the runtime, including ticks that do
# nothing — it is the "last time the loop considered this runtime"
# stamp, not a "last time it worked" stamp.

#: The scheduled input mode of one active round. It must be listed in
#: the mission YAML ``input_schema.properties.mode.enum`` (the
#: ``anyOf`` scheduled branch accepts ``{mode}`` alone, so a round
#: needs no ``message``/``chat_id`` to pass Layer 1 — ``chat_id`` is
#: attached best-effort when the session's history knows it).
ROUND_MODE = "active_round"

#: Tick-lock margin: the lock lives one tick interval plus this, so a
#: slow tick still holds the lock while it decides, but a crashed tick
#: never blocks the next sweep for longer than one interval + margin.
ACTIVE_TICK_LOCK_MARGIN_SECONDS = 60


def active_max_runs() -> int:
    """The F9+F10 auto-deactivate cap from config (default 5)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_active_max_runs", 5) or 5)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 5


def active_tick_minutes() -> float:
    """The beat sweep interval from config (default 5 minutes)."""
    try:
        from app.config import settings

        return float(getattr(settings, "mission_runtime_active_tick_minutes", 5) or 5)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 5.0


def active_refresh_hours() -> float:
    """The empty-todo rest before a setup refresh, from config (default 1h)."""
    try:
        from app.config import settings

        return float(getattr(settings, "mission_runtime_active_refresh_hours", 1) or 1)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 1.0


def active_tick_lock_key(runtime_id: str) -> str:
    """Redis lock key for one runtime's tick (SET NX, one round at a time)."""
    return f"active-runtime:tick:{runtime_id}"


def active_tick_lock_ttl_seconds(tick_minutes: float | None = None) -> int:
    """Lock TTL: one tick interval plus the safety margin."""
    interval = active_tick_minutes() if tick_minutes is None else float(tick_minutes)
    return int(interval * 60) + ACTIVE_TICK_LOCK_MARGIN_SECONDS


# Input key a round carries: the id of the todo this round works on.
# The tick picks it (first open todo, priority order) and the worker
# closes exactly that row when the round SUCCEEDS — no text matching.
ROUND_TARGET_TODO_KEY = "target_todo_id"


def round_target_todo_id(input_data: dict | None) -> int | None:
    """The todo id an active round targets, or None (not a round / no target)."""
    if not isinstance(input_data, dict) or input_data.get("mode") != ROUND_MODE:
        return None
    value = input_data.get(ROUND_TARGET_TODO_KEY)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def build_round_input(
    runtime: dict | MissionRuntime,
    *,
    chat_id: str | None = None,
    target_todo: dict | None = None,
) -> dict:
    """The execution input for one active round.

    ``mode`` is ``active_round`` (scheduled form — Layer 1 accepts
    ``{mode}`` alone); ``message`` tells the agent this is an
    automatic round, not a new user message, so it works the open
    todos the graph loads from the DB instead of waiting for a user
    ask. The slim runtime record carries the gate through (layer 2
    lets ``task`` through because the runtime is determined), and
    ``mission_runtime_id`` pins the execution to this runtime
    generation for the history filter (D8). ``chat_id`` rides along
    only when the session's history knows it — without it the agent
    works the todos and records results in work state instead of
    replying in chat. ``target_todo`` (a todo dict with an int
    ``id``) is the one todo THIS round works on: its id rides in the
    input (``target_todo_id``) and the message names it, so the agent
    does that one todo and the worker closes it when the round
    succeeds. A round without a target (no id) closes nothing.
    """
    slim = slim_runtime_dict(runtime)
    if slim is None:
        raise ValueError("cannot build a round input without a determined runtime")
    runtime_id = None
    if isinstance(runtime, dict):
        runtime_id = runtime.get("id")
    message = (
        "Vòng làm việc tự động của mission runtime active — không phải tin nhắn "
        "mới của user. Làm các todo đang mở theo thứ tự (đã load từ todo list "
        "của runtime), cập nhật todo khi xong, rồi sắp xếp lại todo cho vòng sau. "
        "Chỉ trả lời trong chat khi input có chat_id."
    )
    target_id = target_todo.get("id") if isinstance(target_todo, dict) else None
    target_content = normalize_todo_content((target_todo or {}).get("content"))
    if isinstance(target_id, int) and not isinstance(target_id, bool) and target_content:
        message += f" Todo của vòng này (làm đúng việc này): #{target_id} — {target_content}"
    else:
        target_id = None
    input_data: dict = {
        "mode": ROUND_MODE,
        "message": message,
        "mission_runtime": slim,
        "mission_runtime_id": runtime_id,
    }
    if target_id is not None:
        input_data[ROUND_TARGET_TODO_KEY] = target_id
    if chat_id:
        input_data["chat_id"] = chat_id
    return input_data


def setup_items_to_refresh(
    setup_todos: list[str] | None, existing_todos: list[dict] | None
) -> list[str]:
    """Setup items a refresh may re-add (F11 — never repeat old work).

    A setup item is re-added ONLY when the runtime has NO row for it
    at all — not completed, not open, not waiting for approval, not
    rejected. A completed item is done forever (re-adding it would
    redo finished work); an open item is already in the list; a
    pending_approval item waits for a human; a rejected item was
    refused by a human. So a refresh after everything is done adds
    nothing — and the tick then deactivates the runtime as
    ``setup_exhausted`` instead of ticking an empty list forever.
    """
    known = {
        todo_content_hash(t.get("content"))
        for t in (existing_todos or [])
        if isinstance(t, dict) and normalize_todo_content(t.get("content"))
    }
    out: list[str] = []
    for content in setup_todos or []:
        content = normalize_todo_content(content)
        if not content or content in out:
            continue
        if todo_content_hash(content) in known:
            continue
        out.append(content)
    return out


# --- Phase 6 (final): worker budget (W2) + subagent_type (W4) --------
#
# W2 — the worker used to share the caller's budget pool (the same
# ``tool_budget`` / ``shared_counters`` through ``for_subagent``), so a
# runaway worker ate the main agent's budget and a main agent at its
# cap left the worker nothing — or, worse, the worker could keep
# spending after the main agent was capped, because the pool was
# shared. The worker now gets its OWN counters (see
# ``HookMiddleware.for_subagent(worker_budget=...)``): two separate
# pools, enforced at the same middleware point as the layer-2 gate.
#
# The cap values are DEFAULTS, not tran decisions (2026-12-09 — no
# decision from tran exists yet): max_tool_calls defaults to 10 by
# analogy with the caps already in force (MCP cap 10 per tool,
# ``max_tool_calls_per_flow=10``); max_result_tokens defaults to 0 =
# the token cap is OFF until live worker result sizes are measured
# (a token number picked without live data would be a guess either
# way — the call cap is the deterministic bound that ships now).
# Per-mission override lives in the mission YAML
# (``execution.worker_budget: {max_tool_calls, max_result_tokens}``);
# the global config below is the fallback. Tran can change either
# number without a code change.
#
# The cap is per worker middleware instance, i.e. per RUN (one
# ``_build_worker_subagent`` per run, cached by ``_LazyWorkerSubagent``):
# every ``task`` invocation in the same run draws from the same pool.
# A round (phase 5) is one run, so the cap is also per round.


@dataclass
class WorkerBudget:
    """The worker's own budget pool (W2, phase 6).

    ``max_tool_calls`` bounds the worker's total tool calls in one
    run; ``max_result_tokens`` bounds the worker's total tool-result
    tokens in the same run (0 = no token cap — the call cap alone
    bounds it). Both are per-run, not per ``task`` invocation.
    """

    max_tool_calls: int = 10
    max_result_tokens: int = 0

    @classmethod
    def from_mission(cls, mission: dict | None) -> "WorkerBudget":
        """Per-mission YAML override, else the global config defaults.

        Reads ``mission["execution"]["worker_budget"]`` when present
        (``{"max_tool_calls": N, "max_result_tokens": M}`` — either key
        may be omitted); any malformed value falls back to the global
        default for that key, never to a crash.
        """
        budget = cls(
            max_tool_calls=worker_max_tool_calls(),
            max_result_tokens=worker_max_result_tokens(),
        )
        raw = ((mission or {}).get("execution") or {}).get("worker_budget")
        if not isinstance(raw, dict):
            return budget
        try:
            calls = int(raw.get("max_tool_calls", budget.max_tool_calls))
            if calls >= 0:
                budget.max_tool_calls = calls
        except (TypeError, ValueError):
            pass
        try:
            tokens = int(raw.get("max_result_tokens", budget.max_result_tokens))
            if tokens >= 0:
                budget.max_result_tokens = tokens
        except (TypeError, ValueError):
            pass
        return budget


def worker_max_tool_calls(mission: dict | None = None) -> int:
    """The W2 worker call cap: mission YAML override, else config.

    Default 10 (analogy: MCP cap 10, ``max_tool_calls_per_flow=10``) —
    a default to run on, NOT a tran decision (see the WorkerBudget
    note above).
    """
    raw = ((mission or {}).get("execution") or {}).get("worker_budget")
    if isinstance(raw, dict):
        try:
            value = int(raw.get("max_tool_calls"))
            if value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        from app.config import settings

        return int(
            getattr(settings, "mission_runtime_worker_max_tool_calls", 10) or 10
        )
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 10


def worker_max_result_tokens(mission: dict | None = None) -> int:
    """The W2 worker result-token cap: mission YAML override, else config.

    Default 0 = OFF (see the WorkerBudget note above — no live
    measurement exists yet to ground a token number).
    """
    raw = ((mission or {}).get("execution") or {}).get("worker_budget")
    if isinstance(raw, dict):
        try:
            value = int(raw.get("max_result_tokens"))
            if value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        from app.config import settings

        return int(
            getattr(settings, "mission_runtime_worker_max_result_tokens", 0) or 0
        )
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 0


# --- Phase 6 (final): declared subagent types (W4) ---------------------
#
# The ``task`` tool takes ``subagent_type`` (a required field of its
# schema), but nothing ever checked the value: a model inventing a
# type got deepagents' own "unknown subagent" error at best, and a
# missing type was silently ambiguous. The enforcement lives in
# ``HookMiddleware`` (same point as the layer-2 gate) and covers both
# the flow branch and the free-form branch, because both call ``task``
# through the same middleware instance.
#
# Declared types = the mission's ``execution.subagents`` (each entry's
# ``name`` — what the model passes, e.g. ``"lark-worker"`` — plus its
# ``agent_id`` as an alias, e.g. ``"agent_lark_worker"``) plus the
# framework's built-in ``"general-purpose"`` subagent, which
# ``build_deep_agent`` always adds alongside the worker
# (``runtime/deep_agent.py::_subagents_inherit_main_middleware``).
# ``None`` means the mission carries no ``execution`` dict at all, so
# there is nothing to enforce against — the call passes through and
# deepagents' own validation remains the backstop (this is also what
# keeps the phase-2 unit tests, which build middleware without a
# mission, passing unchanged).
#
# A MISSING type is denied whenever the declared set is known: even a
# mission with a single declared worker still has the implicit
# general-purpose subagent, so "the only type" never holds in
# practice — guessing would route file work to a sandbox-less GP
# agent or research to the worker. Deny with the available list, let
# the model correct course.


def declared_subagent_types(mission: dict | None) -> set[str] | None:
    """Subagent types a ``task`` call may name for this mission.

    ``None`` when the mission dict carries no ``execution`` section
    (unknown — unenforceable); otherwise ``{"general-purpose"}`` plus
    every declared subagent's ``name`` and ``agent_id``.
    """
    if not isinstance(mission, dict):
        return None
    execution = mission.get("execution")
    if not isinstance(execution, dict):
        return None
    declared: set[str] = {"general-purpose"}
    for entry in execution.get("subagents") or []:
        if not isinstance(entry, dict):
            continue
        for key in ("name", "agent_id"):
            value = str(entry.get(key) or "").strip()
            if value:
                declared.add(value)
    return declared


def _harness_summary(harness: object | None) -> dict | None:
    """Small JSON-safe summary of an effective harness (or None)."""
    if harness is None:
        return None
    summary: dict = {}
    for attr in ("router", "tool_budget", "flow_subgraph", "loops"):
        value = getattr(harness, attr, None)
        if value is not None:
            summary[attr] = True
    return summary or None


# --- Phase 2: the single accessor for a determined runtime -----------
#
# Layer 2 (the middleware `task` gate) and layer 1 (the router execute
# gate) both read the runtime through :func:`get_mission_runtime` and
# :func:`mission_runtime_determined` — never by reaching into
# ``execution_input["mission_runtime"]`` directly. Under F3 the runtime
# will live in its own DB table; only this accessor changes then (a DB
# lookup by (session_id, mission_id)), the gates stay untouched.


def get_mission_runtime(source: object | None) -> MissionRuntime | None:
    """Read a determined runtime from any carrier (phase 2 accessor).

    Accepts a ``MissionRuntime``, a ``to_dict()`` snapshot (full or
    slim — see :func:`slim_runtime_dict`), or an ``execution_input``
    dict carrying it under ``MISSION_RUNTIME_INPUT_KEY``. Anything
    else (None, a wrong shape, a record without a mission_id) is
    "no runtime" — the caller treats it as undetermined, never as an
    error. Never raises, never touches the DB (F3 swaps the inside
    for a table lookup later).
    """
    if source is None:
        return None
    if isinstance(source, MissionRuntime):
        return source if source.mission_id else None
    if isinstance(source, dict):
        data = source.get(MISSION_RUNTIME_INPUT_KEY)
        if isinstance(data, dict):
            return get_mission_runtime(data)
        if source.get("mission_id"):
            try:
                return MissionRuntime.from_dict(source)
            except Exception:  # noqa: BLE001 — malformed record = undetermined
                return None
        return None
    return None


def mission_runtime_determined(runtime: object | None) -> bool:
    """True when the runtime record names a mission for a session."""
    resolved = get_mission_runtime(runtime)
    return resolved is not None and bool(resolved.mission_id)


def slim_runtime_dict(runtime: dict | MissionRuntime | None) -> dict | None:
    """The small record that rides in ``execution_input``.

    The full ``to_dict()`` snapshot carries the whole mission dict
    (kilobytes — it would blow the 8 KiB merged-input cap and fail
    Layer-1 validation at ``create_execution``). The gate only needs
    identity + provenance, so the router attaches this slim record;
    the full snapshot stays in RouterState / the endpoint response.
    """
    resolved = get_mission_runtime(runtime)
    if resolved is None:
        return None
    return {
        "mission_id": resolved.mission_id,
        "session_id": resolved.session_id,
        "thread_id": resolved.thread_id,
        "source": resolved.source,
    }


def resolve_run_mission_runtime(
    mission: dict | None,
    state: dict | None,
    input_data: dict | None,
) -> MissionRuntime | None:
    """Determine the runtime for a run that bypassed the router (phase 2).

    Rules only (F2) — the same rule shapes the router uses, applied
    to the run's own facts:

    1. ``execution_input["mission_runtime"]`` (router path) — carried
       through, never re-derived.
    2. A scheduled ``mode`` in the input (loop runs) — source ``mode``.
    3. A card action in the input (``card_action`` / ``incident_ref``)
       — source ``card``.
    4. Anything else (direct admin dispatch, ad-hoc graph invoke with
       a bare ``{"message": ...}``) — undetermined (None). The layer-2
       gate then denies ``task`` until the caller supplies a runtime.

    The mission dict is the run's mission (it is a parameter, so the
    mission is *known* here) — but "known" is not "determined" under
    invariant 1: determination means a rule above traced this run to
    its mission for this session. A bare direct invoke has no such
    trace, so it stays undetermined on purpose.
    """
    carried = get_mission_runtime(input_data)
    if carried is not None:
        return carried
    state = state or {}
    input_data = input_data or {}
    mission = mission or {}
    mission_id = str(mission.get("mission_id") or state.get("mission_id") or "")
    if not mission_id:
        return None
    session_id = str(state.get("session_id") or "")
    if input_data.get("mode"):
        return MissionRuntime(
            mission_id=mission_id,
            session_id=session_id,
            mission=dict(mission),
            thread_id=f"{session_id}:{mission_id}",
            source="mode",
        )
    if input_data.get("card_action") or input_data.get("incident_ref"):
        return MissionRuntime(
            mission_id=mission_id,
            session_id=session_id,
            mission=dict(mission),
            thread_id=f"{session_id}:{mission_id}",
            source="card",
        )
    return None


def resolve_mission_runtime(
    mission_id: str,
    session_id: str,
    input_data: dict | None = None,
    *,
    mission: dict | None = None,
    catalog: dict | None = None,
    agent_version: dict | None = None,
    source: str = "classify",
) -> MissionRuntime:
    """Resolve one mission into a runnable MissionRuntime.

    ``mission`` is the mission dict snapshot (9 keys via
    ``mission_to_dict``); when it is None the snapshot carries only the
    id and the caller must fill it (the router always passes the
    mission dict it already holds). ``catalog`` is the router catalog
    for the mission (skills/flows/mode_map); ``agent_version`` is the
    already-resolved active version (``{"version", "model",
    "allowed_tools"}``) — this function never opens the DB itself, so
    version/harness resolution stays with the existing callers in
    phase 1 (D4). The effective harness is resolved best-effort here
    (it reads its own cache/DB through ``effective_harness``); a
    failure leaves ``harness=None`` with a note instead of raising —
    the runtime is still determined, only less described.
    """
    mission_dict = dict(mission) if mission else {"mission_id": mission_id}
    catalog = catalog or {}
    runtime = MissionRuntime(
        mission_id=mission_id,
        session_id=session_id,
        mission=mission_dict,
        thread_id=f"{session_id}:{mission_id}",
        agent_version=dict(agent_version) if agent_version else None,
        skills=list(catalog.get("skills") or []),
        flows=list(catalog.get("flows") or []),
        mode_map=dict(catalog.get("mode_map") or {}),
        todos=[],
        source=source,
    )
    execution_config = mission_dict.get("execution") or {}
    try:
        from runtime.harness.registry import effective_harness

        runtime.harness = effective_harness(mission_id, execution_config)
    except Exception as exc:  # noqa: BLE001 — harness is advisory here
        logger.warning("MissionRuntime %s: effective harness failed: %s", mission_id, exc)
        runtime.notes.append(f"effective harness unavailable: {exc}")
    return runtime
