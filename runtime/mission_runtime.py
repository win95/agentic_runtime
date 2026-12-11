"""MissionRuntime — one resolved instance of a mission for one session."""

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
        """Hydrate a runtime from its DB row (F3, phase 3)."""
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


# the service's persist path and the flow's todo block) ----------------
#
# The DB row is the source of truth; these functions only shape todo
# data. They never touch the DB, so the gates (which stay sync and
# input-based) and the async service can both use them.

TODO_AGENT_STATUSES = frozenset({"pending", "in_progress", "completed"})

_WHITESPACE_RE = re.compile(r"\s+")

# A round names its target todo to the agent as "#<id> — <content>"
# (round_todo_label, used in build_round_input). Agents echo that label
# back as the todo content in write_todos, with either dash (— or -),
# so the agent-side normalizer strips this label before content
# matching — otherwise an agent-reported completion lands as a new
# "outside setup list" row instead of closing the runtime todo.
_ROUND_TODO_LABEL_RE = re.compile(r"^#\d+\s+[—-]\s+")


def round_todo_label(todo_id: int, content: str) -> str:
    """How a round shows its target todo to the agent: ``#<id> — <content>``."""
    return f"#{todo_id} — {content}"


_ROUND_TODO_LABEL_ID_RE = re.compile(r"^#(\d+)\s+[—-]\s+")


def strip_round_todo_label(content: str) -> str:
    """Drop a leading round label (``#<id> — `` or ``#<id> - ``) from todo content."""
    return _ROUND_TODO_LABEL_RE.sub("", content, count=1)


def round_todo_label_id(content: object) -> int | None:
    """The todo id in a leading round label (either dash), or None."""
    if not isinstance(content, str):
        return None
    match = _ROUND_TODO_LABEL_ID_RE.match(normalize_todo_content(content))
    return int(match.group(1)) if match else None


def normalize_todo_content(content: object) -> str:
    """One line, single spaces, no surrounding whitespace."""
    if not isinstance(content, str):
        return ""
    return _WHITESPACE_RE.sub(" ", content).strip()


def todo_content_hash(content: str) -> str:
    """Dedupe key for one todo inside one runtime (F12 merge rule)."""
    return hashlib.sha256(normalize_todo_content(content).encode("utf-8")).hexdigest()[:16]


def normalize_agent_todos(todos: object) -> list[dict]:
    """Validate an agent's final todo list into [{content, status}]."""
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
    """The mission's setup todo list (``execution.setup_todos``)."""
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
    """Merge two todo lists (F12 — same session, one list)."""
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
    """The todo block a prompt carries (open todos only)."""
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
    """Age of a runtime in days, from its last activity."""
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
    """The per-session checkpointer thread for one runtime generation."""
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
    """The checkpointer thread for one run (F8, per-session)."""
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


def _normalize_budget_stops(raw: object) -> dict:
    """Validate the budget-stop map: {todo_id: {count, cycle}}."""
    if not isinstance(raw, dict):
        return {}
    stops: dict[str, dict] = {}
    for todo_id, entry in raw.items():
        if not isinstance(todo_id, str) or not todo_id:
            continue
        if not isinstance(entry, dict):
            continue
        try:
            count = int(entry.get("count") or 0)
            cycle = int(entry.get("cycle") or 0)
        except (TypeError, ValueError):
            continue
        if count <= 0 or cycle < 0:
            continue
        stops[todo_id] = {"count": count, "cycle": cycle}
    return dict(list(stops.items())[-BUDGET_STOP_MAX_TODOS:])


def _normalize_no_progress(raw: object) -> dict:
    """Validate the no-progress map: {todo_id: {count, cycle}}."""
    if not isinstance(raw, dict):
        return {}
    stagnant: dict[str, dict] = {}
    for todo_id, entry in raw.items():
        if not isinstance(todo_id, str) or not todo_id:
            continue
        if not isinstance(entry, dict):
            continue
        try:
            count = int(entry.get("count") or 0)
            cycle = int(entry.get("cycle") or 0)
        except (TypeError, ValueError):
            continue
        if count <= 0 or cycle < 0:
            continue
        stagnant[todo_id] = {"count": count, "cycle": cycle}
    return dict(list(stagnant.items())[-NO_PROGRESS_MAX_TODOS:])


def normalize_work_state(raw: object) -> dict:
    """Validate a stored work_state dict into its canonical shape."""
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
    state = {
        "artifacts": artifacts[-WORK_STATE_MAX_ARTIFACTS:],
        "last_outcome": str(outcome or "")[:WORK_STATE_MAX_OUTCOME_CHARS],
        "last_execution_id": str(execution_id or ""),
    }
    # The breaker map rides in work_state but stays out of the canonical
    # shape while empty, so the empty state keeps its pinned 3-key form.
    stops = _normalize_budget_stops(raw.get("budget_stops"))
    if stops:
        state["budget_stops"] = stops
    # Same treatment for the no-progress map and the previous outcome
    # (the chain's outcome-change signal) — out while empty.
    stagnant = _normalize_no_progress(raw.get("no_progress"))
    if stagnant:
        state["no_progress"] = stagnant
    previous = raw.get("previous_outcome")
    if isinstance(previous, str) and previous.strip():
        state["previous_outcome"] = previous[:WORK_STATE_MAX_OUTCOME_CHARS]
    return state


def artifact_from_result_file(entry: object) -> dict | None:
    """One durable artifact from a ``result["files"]`` entry."""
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
    """Merge one execution's leftovers into the stored work state."""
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
        # The outcome this merge replaces is the next chain's
        # "previous" outcome (its change signal) — stash it first.
        old_outcome = state.get("last_outcome") or ""
        state["last_outcome"] = str(last_outcome)[:WORK_STATE_MAX_OUTCOME_CHARS]
        if old_outcome:
            state["previous_outcome"] = old_outcome[:WORK_STATE_MAX_OUTCOME_CHARS]
        else:
            state.pop("previous_outcome", None)
    if last_execution_id is not None:
        state["last_execution_id"] = str(last_execution_id)
    cap = work_state_max_chars() if max_chars is None else int(max_chars)
    # The previous outcome is the most expendable part: drop it
    # before shrinking the outcome or the artifacts.
    if "previous_outcome" in state and len(json.dumps(state, ensure_ascii=False)) > cap:
        state.pop("previous_outcome", None)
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


def _budget_stop_cycle(entry: dict) -> int | None:
    """The cycle a budget-stop entry belongs to (None when absent/invalid)."""
    try:
        value = entry.get("cycle")
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def budget_stop_count(work_state: dict | None, todo_id: object, cycle: int) -> int:
    """Consecutive budget-stops on a todo in this cycle (0 if none/other cycle)."""
    stops = normalize_work_state(work_state).get("budget_stops") or {}
    entry = stops.get(str(todo_id))
    if not isinstance(entry, dict) or _budget_stop_cycle(entry) != int(cycle):
        return 0
    return max(0, int(entry.get("count") or 0))


def is_todo_circuit_broken(work_state: dict | None, todo_id: object, cycle: int) -> bool:
    """True when a todo hit the breaker limit this cycle."""
    return budget_stop_count(work_state, todo_id, cycle) >= BUDGET_STOP_BREAKER_LIMIT


def record_budget_stop(work_state: dict | None, todo_id: object, cycle: int) -> dict:
    """One more consecutive budget-stop on a todo (this cycle)."""
    state = normalize_work_state(work_state)
    stops = dict(state.get("budget_stops") or {})
    key = str(todo_id)
    entry = stops.get(key) or {}
    if not isinstance(entry, dict) or _budget_stop_cycle(entry) != int(cycle):
        stops[key] = {"count": 1, "cycle": int(cycle)}
    else:
        stops[key] = {"count": int(entry.get("count") or 0) + 1, "cycle": int(cycle)}
    state["budget_stops"] = dict(list(stops.items())[-BUDGET_STOP_MAX_TODOS:])
    return state


def reset_budget_stop(work_state: dict | None, todo_id: object) -> dict:
    """A round that did not stop clears the todo's consecutive count."""
    state = normalize_work_state(work_state)
    stops = dict(state.get("budget_stops") or {})
    stops.pop(str(todo_id), None)
    if stops:
        state["budget_stops"] = stops
    else:
        state.pop("budget_stops", None)
    return state


def _normalized_outcome(text: object) -> str:
    """Outcome text for comparison: stripped, whitespace collapsed."""
    return " ".join(str(text or "").split())


def round_outcome_changed(work_state: dict | None) -> bool:
    """True when this round's outcome really differs from the last."""
    state = normalize_work_state(work_state)
    new = _normalized_outcome(state.get("last_outcome"))
    if not new:
        return False
    return new != _normalized_outcome(state.get("previous_outcome"))


def _no_progress_cycle(entry: dict) -> int | None:
    """The cycle a no-progress entry belongs to (None when absent/invalid)."""
    try:
        value = entry.get("cycle")
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def no_progress_count(work_state: dict | None, todo_id: object, cycle: int) -> int:
    """Consecutive stagnant rounds on a todo in this cycle (0 if none/other cycle)."""
    stagnant = normalize_work_state(work_state).get("no_progress") or {}
    entry = stagnant.get(str(todo_id))
    if not isinstance(entry, dict) or _no_progress_cycle(entry) != int(cycle):
        return 0
    return max(0, int(entry.get("count") or 0))


def is_todo_no_progress_stuck(work_state: dict | None, todo_id: object, cycle: int) -> bool:
    """True when a todo hit the no-progress limit this cycle."""
    return no_progress_count(work_state, todo_id, cycle) >= active_no_progress_limit()


def record_no_progress(work_state: dict | None, todo_id: object, cycle: int) -> dict:
    """One more consecutive stagnant round on a todo (this cycle)."""
    state = normalize_work_state(work_state)
    stagnant = dict(state.get("no_progress") or {})
    key = str(todo_id)
    entry = stagnant.get(key) or {}
    if not isinstance(entry, dict) or _no_progress_cycle(entry) != int(cycle):
        stagnant[key] = {"count": 1, "cycle": int(cycle)}
    else:
        stagnant[key] = {"count": int(entry.get("count") or 0) + 1, "cycle": int(cycle)}
    state["no_progress"] = dict(list(stagnant.items())[-NO_PROGRESS_MAX_TODOS:])
    return state


def reset_no_progress(work_state: dict | None, todo_id: object) -> dict:
    """A round that made progress clears the todo's consecutive count."""
    state = normalize_work_state(work_state)
    stagnant = dict(state.get("no_progress") or {})
    stagnant.pop(str(todo_id), None)
    if stagnant:
        state["no_progress"] = stagnant
    else:
        state.pop("no_progress", None)
    return state


MISSIONS_RUNTIME_MISSION_ID = "missions_runtime_mission"


def render_base_config_block(mission: dict | None) -> str:
    """Lark Base binding for missions_runtime — injected beside history."""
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


def _same_outcome(outcome: str, shown_summary: str | None) -> bool:
    """True when the history already shows ``outcome`` as a turn Result."""
    if not outcome or not shown_summary:
        return False
    a = re.sub(r"\s+", " ", outcome).strip()
    b = re.sub(r"\s+", " ", shown_summary).strip()
    if a == b:
        return True
    # session_history.truncate_text cuts a long Result and marks the cut.
    cut = " … (truncated)"
    return b.endswith(cut) and len(b) > len(cut) and a.startswith(b[: -len(cut)].rstrip())


def work_state_last_updated(work_state: dict | None, turns: list | None) -> object:
    """Group 6: when the work_state was written, from the history turn.

    The work_state carries no timestamp of its own — its age is the
    previous execution's ``created_at`` (the turn whose execution_id
    matches ``last_execution_id``). None when that turn is not in the
    loaded history (trimmed away): the age cannot be established, so
    no stale marker is drawn rather than a guessed one.
    """
    state = normalize_work_state(work_state)
    last_id = state.get("last_execution_id") or ""
    if not last_id:
        return None
    for turn in turns or []:
        if isinstance(turn, dict) and str(turn.get("execution_id") or "") == str(last_id):
            return turn.get("created_at")
    return None


def render_work_state_block(
    work_state: dict | None,
    *,
    shown_last_result: str | None = None,
    shown_last_execution_id: str | None = None,
    last_updated: object = None,
) -> str:
    """The work-state block a prompt carries (previous run's leftovers)."""
    state = normalize_work_state(work_state)
    # The previous run's outcome is already in the history block as its
    # turn Result: repeating it cost ~300-500 tokens per history copy.
    outcome = state["last_outcome"]
    # Same text only hides the outcome when it is the same execution.
    ids_differ = (
        bool(shown_last_execution_id)
        and bool(state["last_execution_id"])
        and shown_last_execution_id != state["last_execution_id"]
    )
    if not ids_differ and _same_outcome(outcome, shown_last_result):
        outcome = ""
    if not state["artifacts"] and not outcome:
        return ""
    lines = ["Việc đang làm dở (mission runtime — tiếp tục từ lần trước):"]
    # Group 6: work_state older than the TTL is marked stale so the
    # agent verifies it before acting. RAG docs have no such marker:
    # retrieved chunks carry no timestamp (the Qdrant payload stores
    # doc_id/title/content only; ingest never wrote one), so the
    # 7-day doc TTL cannot be enforced until ingest stores an
    # indexed_at — see the proposal doc §6. History turns already
    # show their own created_at and never reach the TTL: F5 expires
    # a session after 1 day idle, so a continued session's turns are
    # younger than the TTL by construction.
    if last_updated is not None:
        age_days = session_age_days(last_updated)
        if age_days > freshness_work_state_max_age_days():
            lines.append(
                "(Cảnh báo: nội dung này đã cũ hơn "
                f"{freshness_work_state_max_age_days():g} ngày — kiểm chứng trước khi dùng.)"
            )
    if outcome:
        lines.append(f"Kết quả lần trước: {outcome}")
    for item in state["artifacts"]:
        ref = item.get("minio_key") or item.get("url") or ""
        size = f" ({item['size']} bytes)" if item.get("size") else ""
        lines.append(f"- File: {item.get('filename') or ref}{size} — {ref}")
    return "\n".join(lines)


#
# An active runtime is a beat-driven CYCLE loop, NOT a ``while True``
# in a Celery task — see docs/mission-runtime.md §"Triển khai pha 5
# (chu kỳ)" for the runner choice and the per-tick order.
#
# One cycle: the worker chains rounds (one todo per round) until the
# todo list is empty, then the cycle completes (recorded output only,
# no Lark message) and rests until the next cycle. The 5-minute beat
# only starts cycles and guards them; it never paces todos.

#: The scheduled input mode of one active round. It must be listed in
#: the mission YAML ``input_schema.properties.mode.enum`` (the
#: ``anyOf`` scheduled branch accepts ``{mode}`` alone, so a round
#: needs no ``message``/``chat_id`` to pass Layer 1 — ``chat_id``,
#: ``message_id`` and ``sender_id`` are attached best-effort from the
#: session's latest message so the round can reply and check freebusy).
ROUND_MODE = "active_round"


def is_active_round_input(input_data: object) -> bool:
    """True for an execution input the runtime generated for an active round."""
    return isinstance(input_data, dict) and input_data.get("mode") == ROUND_MODE

#: Tick-lock margin: the lock lives one tick interval plus this, so a
#: slow tick still holds the lock while it decides, but a crashed tick
#: never blocks the next sweep for longer than one interval + margin.
ACTIVE_TICK_LOCK_MARGIN_SECONDS = 60

#: Chain-lock TTL: the worker chain holds the tick lock only while it
#: decides + dispatches one round (fast DB work), so a crashed chain
#: never blocks the next sweep for longer than this.
ACTIVE_CHAIN_LOCK_TTL_SECONDS = 60


def active_max_cycles() -> int:
    """The F9+F10 auto-deactivate cap, in completed cycles (default 5)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_active_max_cycles", 5) or 5)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 5


def active_tick_minutes() -> float:
    """The beat sweep interval from config (default 5 minutes)."""
    try:
        from app.config import settings

        return float(getattr(settings, "mission_runtime_active_tick_minutes", 5) or 5)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 5.0


def active_cycle_rest_minutes() -> float:
    """The rest between cycles, from config (default 60 minutes)."""
    try:
        from app.config import settings

        return float(getattr(settings, "mission_runtime_active_cycle_rest_minutes", 60) or 60)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 60.0


def active_max_todos_per_cycle() -> int:
    """The per-cycle todo cap from config (default 20, never hard-coded)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_active_max_todos_per_cycle", 20) or 20)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 20


def active_no_progress_limit() -> int:
    """Stagnant rounds before a todo stops chaining (default 3)."""
    try:
        from app.config import settings

        return int(getattr(settings, "mission_runtime_active_no_progress_limit", 3) or 3)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 3


def freshness_work_state_max_age_days() -> float:
    """Group 6: work_state older than this (days) is marked stale."""
    try:
        from app.config import settings

        return float(getattr(settings, "freshness_work_state_max_age_days", 1.0) or 1.0)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 1.0


def adaptive_worker_budget_factor() -> float:
    """Group 7: budget multiplier for a productive cap-hit (default 1.5x)."""
    try:
        from app.config import settings

        return float(getattr(settings, "adaptive_worker_budget_factor", 1.5) or 1.5)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 1.5


def adaptive_worker_budget_ceiling_tokens() -> int:
    """Group 7: ceiling for the adaptive worker budget (default 600k)."""
    try:
        from app.config import settings

        return int(getattr(settings, "adaptive_worker_budget_ceiling_tokens", 600000) or 600000)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return 600000


def adaptive_worker_max_tokens(
    work_state: dict | None, todo_id: object, cycle: int, base_tokens: int
) -> int:
    """Group 7: the worker token cap for one todo's round this cycle.

    A todo that hit the budget cap LAST cycle while still making
    progress (no stagnant streak recorded for it that cycle) earns a
    higher budget this cycle — base x factor, never above the ceiling.
    The raise applies while the last recorded stop is from the
    previous cycle: a fresh stop this cycle consumes it (the budget
    returns to base instead of escalating mid-cycle), and a stagnant
    todo never earns it (the no-progress stop already handles it).
    """
    if todo_id is None or int(cycle or 0) <= 0 or int(base_tokens or 0) <= 0:
        return int(base_tokens or 0)
    stops = normalize_work_state(work_state).get("budget_stops") or {}
    entry = stops.get(str(todo_id))
    if not isinstance(entry, dict):
        return int(base_tokens)
    if int(entry.get("cycle") or -1) != int(cycle) - 1:
        return int(base_tokens)
    if int(entry.get("count") or 0) < 1:
        return int(base_tokens)
    if no_progress_count(work_state, todo_id, int(cycle) - 1) > 0:
        return int(base_tokens)
    raised = int(int(base_tokens) * adaptive_worker_budget_factor())
    return min(raised, adaptive_worker_budget_ceiling_tokens())


def active_tick_lock_key(runtime_id: str) -> str:
    """Redis lock key for one runtime's tick (SET NX, one round at a time)."""
    return f"active-runtime:tick:{runtime_id}"


def active_tick_lock_ttl_seconds(tick_minutes: float | None = None) -> int:
    """Lock TTL: one tick interval plus the safety margin."""
    interval = active_tick_minutes() if tick_minutes is None else float(tick_minutes)
    return int(interval * 60) + ACTIVE_TICK_LOCK_MARGIN_SECONDS


# Input key a round carries: the id of the todo this round works on.
# The dispatcher picks it (first open todo, priority order); the row
# closes only when the agent reports it done in its returned todo
# list — never just because the round succeeded. The key also marks
# an execution as a round (see round_target_todo_id).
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
    message_id: str | None = None,
    sender_id: dict | None = None,
) -> dict:
    """The execution input for one active round."""
    slim = slim_runtime_dict(runtime)
    if slim is None:
        raise ValueError("cannot build a round input without a determined runtime")
    runtime_id = None
    if isinstance(runtime, dict):
        runtime_id = runtime.get("id")
    header = (
        "Vòng làm việc tự động của mission runtime active — không phải tin nhắn "
        "mới của user. Chỉ trả lời trong chat khi input có chat_id."
    )
    target_id = target_todo.get("id") if isinstance(target_todo, dict) else None
    target_content = normalize_todo_content((target_todo or {}).get("content"))
    if isinstance(target_id, int) and not isinstance(target_id, bool) and target_content:
        # One todo per round: name only that todo (no "work the whole
        # list" instruction to contradict it) and how to close it. The
        # input gate caps string fields, so the todo text is shortened
        # when needed; the #id label is what the sync matches on.
        from runtime.security import MAX_STRING_FIELD_CHARS

        lead = f"{header} Todo của vòng này: "
        tail = (
            ". Làm xong bằng tool thật thì gọi write_todos với todo này "
            "(giữ nguyên nhãn #id), status completed."
        )
        label = round_todo_label(target_id, target_content)
        room = MAX_STRING_FIELD_CHARS - len(lead) - len(tail)
        if len(label) > room:
            label = label[: max(room - 1, 0)].rstrip() + "…"
        message = lead + label + tail
    else:
        target_id = None
        message = (
            f"{header} Làm các todo đang mở theo thứ tự (đã load từ todo list "
            "của runtime), cập nhật todo khi xong, rồi sắp xếp lại todo cho vòng sau."
        )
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
    # Reply context from the session's latest message (same shape as
    # an interactive turn's input): message_id for in-thread replies,
    # sender_id dict {open_id, user_id, union_id} for freebusy scope.
    if message_id:
        input_data["message_id"] = message_id
    if isinstance(sender_id, dict) and sender_id.get("open_id"):
        input_data["sender_id"] = dict(sender_id)
    return input_data


def setup_items_to_refresh(
    setup_todos: list[str] | None, existing_todos: list[dict] | None
) -> list[str]:
    """Setup items a refresh may re-add (F11 — never repeat old work)."""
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
# Tran 2026-12-10: the real bound is TOKENS. ``max_tool_calls``
# (default 100) is only a runaway-loop ceiling; ``max_tokens``
# (default 300000) caps the cumulative input+output tokens of the
# worker's model calls in one run, read from each response's real
# usage metadata (estimated from the prompt/reply text only when a
# response carries no usage — see HookMiddleware.wrap_model_call).
# At ~90% the worker is told to write its file, upload and return; at
# 100% its tool calls are denied and the run returns the partial
# result plus the stop reason. ``max_result_tokens`` (default 0 = off)
# still caps the tool-RESULT tokens charged into the worker pool.
# Per-mission override lives in the mission YAML
# (``execution.worker_budget: {max_tool_calls, max_tokens,
# max_result_tokens}``); the global config below is the fallback.
#
# The cap is per worker middleware instance, i.e. per RUN (one
# ``_build_worker_subagent`` per run, cached by ``_LazyWorkerSubagent``):
# every ``task`` invocation in the same run draws from the same pool.
# A round (phase 5) is one run, so the cap is also per round.

DEFAULT_WORKER_MAX_TOOL_CALLS = 100
DEFAULT_WORKER_MAX_TOKENS = 300_000
# Fraction of max_tokens at which the "budget nearly exhausted" notice
# is injected into the worker's next model call.
WORKER_TOKEN_WARN_RATIO = 0.9
# The near-cap notice also fires early when the calls left (at the last
# call's size — each call re-sends the whole context, so calls grow)
# are no more than it takes to finish: write the file, upload it, return.
WORKER_FINISH_CALLS = 3

# Budget-stop circuit breaker (item 5, tran 2026-12-10): after this many
# CONSECUTIVE budget-stops on the same todo within one cycle, the todo
# is not chained again that cycle — it stays open and retries next cycle.
BUDGET_STOP_BREAKER_LIMIT = 2
# Max budget-stop entries kept in work_state (one per todo).
BUDGET_STOP_MAX_TODOS = 20
# Max no-progress entries kept in work_state (one per todo).
NO_PROGRESS_MAX_TODOS = 20


@dataclass
class WorkerBudget:
    """The worker's own budget pool (W2, phase 6)."""

    max_tool_calls: int = DEFAULT_WORKER_MAX_TOOL_CALLS
    max_result_tokens: int = 0
    max_tokens: int = DEFAULT_WORKER_MAX_TOKENS

    @classmethod
    def from_mission(cls, mission: dict | None) -> "WorkerBudget":
        """Per-mission YAML override, else the global config defaults."""
        return cls(
            max_tool_calls=worker_max_tool_calls(mission),
            max_result_tokens=worker_max_result_tokens(mission),
            max_tokens=worker_max_tokens(mission),
        )


def _worker_budget_value(
    mission: dict | None, key: str, setting: str, default: int
) -> int:
    """One worker-budget number: mission YAML override, else config."""
    raw = ((mission or {}).get("execution") or {}).get("worker_budget")
    if isinstance(raw, dict) and key in raw:
        try:
            value = int(raw.get(key))
            if value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        from app.config import settings

        value = getattr(settings, setting, default)
        return int(default if value is None else value)
    except Exception:  # noqa: BLE001 — config unreadable: safe default
        return default


def worker_max_tool_calls(mission: dict | None = None) -> int:
    """The W2 worker call ceiling: mission YAML override, else config."""
    return _worker_budget_value(
        mission,
        "max_tool_calls",
        "mission_runtime_worker_max_tool_calls",
        DEFAULT_WORKER_MAX_TOOL_CALLS,
    )


def worker_max_result_tokens(mission: dict | None = None) -> int:
    """The W2 worker result-token cap: mission YAML override, else config."""
    return _worker_budget_value(
        mission,
        "max_result_tokens",
        "mission_runtime_worker_max_result_tokens",
        0,
    )


def worker_max_tokens(mission: dict | None = None) -> int:
    """The worker's model-token cap (input+output per run): YAML, else config."""
    return _worker_budget_value(
        mission,
        "max_tokens",
        "mission_runtime_worker_max_tokens",
        DEFAULT_WORKER_MAX_TOKENS,
    )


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
    """Subagent types a ``task`` call may name for this mission."""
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


#
# Layer 2 (the middleware `task` gate) and layer 1 (the router execute
# gate) both read the runtime through :func:`get_mission_runtime` and
# :func:`mission_runtime_determined` — never by reaching into
# ``execution_input["mission_runtime"]`` directly. Under F3 the runtime
# will live in its own DB table; only this accessor changes then (a DB
# lookup by (session_id, mission_id)), the gates stay untouched.


def get_mission_runtime(source: object | None) -> MissionRuntime | None:
    """Read a determined runtime from any carrier (phase 2 accessor)."""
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
    """The small record that rides in ``execution_input``."""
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
    """Determine the runtime for a run that bypassed the router (phase 2)."""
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
    """Resolve one mission into a runnable MissionRuntime."""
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
