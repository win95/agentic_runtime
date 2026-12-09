"""``write_plan`` node (phase 3, F3/F4): todo skeleton after resolve.

Sits in the router graph between ``resolve_mission`` and ``execute``:
the mission is determined (rules-only, F2), so this node writes the
plan for it — upsert the ``MissionRuntimeRow`` for
``(session_id, mission_id)`` and ensure its todo skeleton in the DB
(``mission_runtime_todos``), before any execution exists. A later
execution in the same session loads the same row + open todos instead
of starting from scratch.

The skeleton is RULES ONLY (v1, no model call — same stance as F2):
the mission's setup list first (``execution.setup_todos`` from the
mission YAML), then one step naming the matched flow, then the
closing verify + reply steps; padded to at least 3 steps, capped at
7. The model refines this skeleton mid-run with ``write_todos``
(``TodoListMiddleware``); the skeleton is the starting point, not a
hard order.

Best-effort by design (like the P1 fast-answer record): no DB on
this path (``deps.db`` is None in some tests) or any DB failure means
"no plan persisted" — the turn still executes, only without a
persisted todo list. Nothing here ever raises.
"""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from runtime.mission_runtime import (
    normalize_todo_content,
    setup_todos_from_mission,
)

logger = logging.getLogger(__name__)

MIN_SKELETON_STEPS = 3
MAX_SKELETON_STEPS = 7

# Generic fillers, used only to reach the 3-step minimum when the
# mission has no setup list and no flow matched. Never invented per
# turn — the list is fixed, so the skeleton stays deterministic.
_GENERIC_FILLERS = (
    "Hiểu yêu cầu từ tin nhắn",
    "Xác định việc cần làm",
    "Thực hiện việc đã xác định",
)

_VERIFY_STEP = "Kiểm tra kết quả trước khi trả lời"
_REPLY_STEP = "Trả lời user trong đúng thread/chat"


def _flow_goal(catalog: dict, flow_id: str | None) -> str:
    if not flow_id:
        return ""
    for flow in (catalog or {}).get("flows") or []:
        if isinstance(flow, dict) and flow.get("id") == flow_id:
            goal = str(flow.get("goal") or "").strip()
            return goal[:120]
    return ""


def build_todo_skeleton(
    *,
    mission: dict | None = None,
    catalog: dict | None = None,
    flow_id: str | None = None,
    intent: str | None = None,
    mode: str | None = None,
    setup_todos: list[str] | None = None,
    max_steps: int = MAX_SKELETON_STEPS,
) -> list[str]:
    """Todo skeleton (3–7 steps) from rules only — no model call.

    Order: setup list (the mission's own plan) → the turn's intent →
    the matched flow's step → verify → reply. ``mode`` (a scheduled
    run) is covered by the flow step via the catalog ``mode_map`` —
    it adds no step of its own. Deterministic for the same inputs.
    """
    steps: list[str] = []
    seen: set[str] = set()

    def _add(step: str) -> None:
        content = normalize_todo_content(step)
        if content and content not in seen:
            seen.add(content)
            steps.append(content)

    for item in setup_todos if setup_todos is not None else setup_todos_from_mission(mission):
        _add(item)
    intent = normalize_todo_content(intent)
    if intent:
        _add(f"Hiểu yêu cầu: {intent[:120]}")
    goal = _flow_goal(catalog or {}, flow_id)
    if flow_id:
        _add(f"Thực hiện flow '{flow_id}'" + (f": {goal}" if goal else ""))
    elif mode:
        _add(f"Chạy chế độ định kỳ '{mode}'")
    _add(_VERIFY_STEP)
    _add(_REPLY_STEP)
    if len(steps) < MIN_SKELETON_STEPS:
        for filler in _GENERIC_FILLERS:
            if len(steps) >= MIN_SKELETON_STEPS:
                break
            _add(filler)
    if len(steps) > max_steps:
        # Setup + flow steps first, closing steps last.
        steps = steps[: max_steps - 2] + steps[-2:]
    return steps


async def write_plan_node_async(state: dict, deps) -> dict:
    """Router node: persist the runtime row + todo skeleton (async).

    Only runs for a determined mission (``resolve_mission`` already
    ran — the graph routes clarify turns away before this node).
    ``deps.db`` None means "no DB on this path": return {} and let
    the turn execute without a persisted plan.
    """
    if not state.get("mission_resolved"):
        return {}
    if deps is None or getattr(deps, "db", None) is None:
        return {}
    mission_id = state.get("mission_id") or ""
    session_id = state.get("session_id") or ""
    if not mission_id or not session_id:
        return {}
    try:
        from app.services import mission_runtime_service as service

        mission = state.get("mission") or {}
        setup = setup_todos_from_mission(mission)
        runtime = await service.ensure_runtime_async(
            mission_id=mission_id,
            session_id=session_id,
            source=state.get("mission_source") or "classify",
            setup_todos=setup,
        )
        skeleton = build_todo_skeleton(
            mission=mission,
            catalog=state.get("catalog") or {},
            flow_id=state.get("flow_id"),
            intent=state.get("intent"),
            mode=state.get("mode"),
            setup_todos=setup,
        )
        todos = await service.ensure_todos_async(runtime.id, skeleton)
        # Phase 4 (F5/F8): the row may be a NEW generation (stale
        # session) whose thread differs from the one resolve_mission
        # assembled — carry the real thread into the state record so
        # execute_node's slim record (and the run's checkpointer
        # thread) key off the generation that actually runs.
        mission_runtime = dict(state.get("mission_runtime") or {})
        mission_runtime["thread_id"] = runtime.thread_id
        mission_runtime["mission_runtime_id"] = runtime.id
        return {
            "mission_runtime_id": runtime.id,
            "mission_runtime": mission_runtime,
            "todos": todos,
            "write_plan": {"skeleton": skeleton, "runtime_id": runtime.id},
        }
    except Exception as exc:  # noqa: BLE001 — plan persistence never blocks a turn
        logger.warning("write_plan failed for %s/%s: %s", session_id, mission_id, exc)
        return {}


def write_plan_node(state: dict, deps) -> dict:
    """Sync twin (direct unit tests): same contract, sync session.

    An ``AsyncSession`` db is served by running the async node on a
    fresh loop (sync callers never run inside one).
    """
    if not state.get("mission_resolved"):
        return {}
    if deps is None or getattr(deps, "db", None) is None:
        return {}
    db = getattr(deps, "db", None)
    if isinstance(db, AsyncSession):
        return asyncio.run(write_plan_node_async(state, deps))
    mission_id = state.get("mission_id") or ""
    session_id = state.get("session_id") or ""
    if not mission_id or not session_id:
        return {}
    try:
        from app.services import mission_runtime_service as service

        mission = state.get("mission") or {}
        setup = setup_todos_from_mission(mission)
        runtime = service.ensure_runtime(
            db,
            mission_id=mission_id,
            session_id=session_id,
            source=state.get("mission_source") or "classify",
            setup_todos=setup,
        )
        skeleton = build_todo_skeleton(
            mission=mission,
            catalog=state.get("catalog") or {},
            flow_id=state.get("flow_id"),
            intent=state.get("intent"),
            mode=state.get("mode"),
            setup_todos=setup,
        )
        todos = service.ensure_todos(db, runtime, skeleton)
        mission_runtime = dict(state.get("mission_runtime") or {})
        mission_runtime["thread_id"] = runtime.thread_id
        mission_runtime["mission_runtime_id"] = runtime.id
        return {
            "mission_runtime_id": runtime.id,
            "mission_runtime": mission_runtime,
            "todos": todos,
            "write_plan": {"skeleton": skeleton, "runtime_id": runtime.id},
        }
    except Exception as exc:  # noqa: BLE001 — plan persistence never blocks a turn
        logger.warning("write_plan failed for %s/%s: %s", session_id, mission_id, exc)
        return {}
