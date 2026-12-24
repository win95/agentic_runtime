"""Mission-runtime row for a run: load before, persist after (phases 3–4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RunRuntime:
    """The session's mission-runtime row as this run sees it."""

    runtime_id: object | None = None
    todos: list = field(default_factory=list)
    thread_id: str | None = None
    work_state: dict = field(default_factory=dict)
    # work_state + cycles_completed, for the adaptive worker budget;
    # None when the row could not be loaded.
    info: dict | None = None


async def load_run_runtime_async(state: dict, mission: dict, input_data: dict) -> RunRuntime:
    """Resolve (or create) the session's runtime row and its open todos.

    Paths that bypassed the router (scheduled, card, direct dispatch)
    create the row here. A session idle longer than
    MISSION_RUNTIME_SESSION_MAX_AGE_DAYS gets a new generation (the old
    row expires, its todos stay as audit). Best-effort: a DB failure
    leaves the run without a persisted plan.
    """
    run = RunRuntime(
        runtime_id=state.get("mission_runtime_id"), todos=list(state.get("todos") or [])
    )
    if not (state.get("session_id") and state.get("mission_id")):
        return run
    try:
        from app.services import mission_runtime_service as service
        from runtime.mission_runtime import (
            normalize_work_state,
            resolve_run_mission_runtime,
            setup_todos_from_mission,
        )

        run_runtime = resolve_run_mission_runtime(mission, state, input_data)
        resolved, outcome = await service.resolve_runtime_for_turn_async(
            mission_id=state.get("mission_id") or "",
            session_id=state.get("session_id") or "",
            source=run_runtime.source if run_runtime else "classify",
            setup_todos=setup_todos_from_mission(mission),
        )
        run.runtime_id = resolved["id"]
        run.thread_id = resolved["thread_id"]
        run.work_state = normalize_work_state(resolved.get("work_state"))
        run.info = {
            "work_state": run.work_state,
            "cycles_completed": int(resolved.get("cycles_completed") or 0),
        }
        if outcome == "new_generation":
            logger.info(
                "Mission runtime: new generation %s for %s/%s (F5 — previous generation expired)",
                resolved.get("generation"),
                state.get("session_id"),
                state.get("mission_id"),
            )
        _row, open_todos = await service.get_runtime_with_open_todos_async(
            state.get("mission_id") or "",
            state.get("session_id") or "",
        )
        run.todos = list(open_todos)
    except Exception as exc:  # noqa: BLE001 — todo load never breaks a run
        logger.warning("Mission runtime todo load failed: %s", exc)
    return run


async def persist_todos_async(
    state: dict, input_data: dict, run: RunRuntime, agent_todos, notes: list[str]
) -> tuple[list, dict]:
    """Write the agent's final todo list; return (open todos, sync summary).

    The F11 gate lives in the service: non-setup proposals become
    pending_approval plus a Lark card, never active rows. Best-effort:
    on a DB failure the in-memory list is returned and no rows change.
    """
    persisted = list(run.todos)
    summary: dict = {}
    if not run.runtime_id:
        return persisted, summary
    try:
        from app.services import mission_runtime_service as service

        summary = await service.sync_todos_from_agent_async(
            run.runtime_id,
            agent_todos,
            execution_id=state.get("execution_id"),
            chat_id=input_data.get("chat_id") if isinstance(input_data, dict) else None,
        )
        row_after, open_after = await service.get_runtime_with_open_todos_async(
            state.get("mission_id") or "",
            state.get("session_id") or "",
        )
        if row_after is not None:
            persisted = list(open_after)
        pending = summary.get("pending_approval") or []
        if pending:
            notes.append(
                "Todo chờ phê duyệt: "
                f"{len(pending)} việc "
                f"(đã gửi {summary.get('cards_sent', 0)} card)"
            )
    except Exception as exc:  # noqa: BLE001 — todo persist never breaks a run
        logger.warning("Mission runtime todo persist failed: %s", exc)
    return persisted, summary


async def save_work_state_async(state: dict, run: RunRuntime, result: dict, summary: str) -> None:
    """Persist the run's leftovers for the next execution's work-state block.

    Durable artifacts (MinIO files from result["files"]) plus the
    outcome summary. Runs after the file export, which produces the
    artifact pointers. Best-effort like the todo sync.
    """
    if not run.runtime_id:
        return
    try:
        from app.services import mission_runtime_service as service

        await service.save_work_state_async(
            run.runtime_id,
            artifacts=list(result.get("files") or []),
            last_outcome=summary or "",
            last_execution_id=state.get("execution_id") or "",
        )
    except Exception as exc:  # noqa: BLE001 — work-state persist never breaks a run
        logger.warning("Mission runtime work-state persist failed: %s", exc)
