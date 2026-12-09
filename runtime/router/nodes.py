"""Fast router nodes: ``fast_answer`` / ``hold`` / ``execute``.

``fast_answer`` returns the reply (recording the turn in the pending
list so a later execution can merge it). ``hold`` schedules the flush
task FIRST and only then appends the turn — appending first and failing
to schedule would enqueue the turn twice (once fail-open, once at
flush). ``execute`` merges pending + current turn into one execution
input and creates the execution via ``create_execution`` (same call
``POST /executions`` makes, no HTTP round-trip).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession

from runtime.router.catalog import catalog_flow_executable
from runtime.router.errors import RouterDispatchError, RouterValidationError
from runtime.router.model import ainvoke_router_model, invoke_router_model
from runtime.router.pending import (
    append_turn,
    clear_turns,
    del_exec_marker,
    read_turns,
    set_exec_marker,
    turn_record,
)
from runtime.router_budget import ROUTE_TIMEOUT_SECONDS_MAX
from runtime.security import MAX_INPUT_JSON_BYTES, wrap_data

logger = logging.getLogger(__name__)

# Wall-clock bound for the understand/draft nodes. This is the
# harness cap (6s = the 7s frame minus 1s margin, C2 2026-12-08):
# the deadline must not equal the frame timeout, or a legal
# route_timeout_seconds is clipped and the node can overrun the
# frame (the previous 7.0 value was the frame budget itself, margin
# 0). The mission timeout is applied separately via min().
_ROUTER_DEADLINE_SECONDS = ROUTE_TIMEOUT_SECONDS_MAX
_DRAFT_TIMEOUT_SECONDS = 3.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redis_client(deps):
    return getattr(deps, "redis_client", None) if deps is not None else None


def _draft_reply(state: dict, deps) -> str | None:
    """One plain model call to draft a fast answer (no tools)."""
    started_at = state.get("started_at") or time.monotonic()
    remaining = _ROUTER_DEADLINE_SECONDS - (time.monotonic() - started_at)
    timeout = min(_DRAFT_TIMEOUT_SECONDS, remaining)
    if timeout < 0.5:
        return None
    system = (
        "Answer briefly, in the user's language, from the intent and "
        "the chat turn below. Do not call any tool."
    )
    human = (
        f"Intent: {state.get('intent') or ''}\n"
        f"Chat turn:\n{wrap_data('router_input', state.get('message_text') or '')}"
    )
    try:
        reply = invoke_router_model(
            deps,
            state,
            [SystemMessage(content=system), HumanMessage(content=human)],
            None,
            timeout,
        )
    except Exception as exc:  # noqa: BLE001 — draft failure fails open
        logger.warning("Router: fast-answer draft failed: %s", exc)
        return None
    from runtime.router.prompt import message_text

    text = (message_text(reply) or "").strip()
    return text or None


async def _draft_reply_async(state: dict, deps) -> str | None:
    """Async twin of :func:`_draft_reply` (Phase E).

    Same deadline math; the model call awaits
    :func:`runtime.router.model.ainvoke_router_model`.
    """
    started_at = state.get("started_at") or time.monotonic()
    remaining = _ROUTER_DEADLINE_SECONDS - (time.monotonic() - started_at)
    timeout = min(_DRAFT_TIMEOUT_SECONDS, remaining)
    if timeout < 0.5:
        return None
    system = (
        "Answer briefly, in the user's language, from the intent and "
        "the chat turn below. Do not call any tool."
    )
    human = (
        f"Intent: {state.get('intent') or ''}\n"
        f"Chat turn:\n{wrap_data('router_input', state.get('message_text') or '')}"
    )
    try:
        reply = await ainvoke_router_model(
            deps,
            state,
            [SystemMessage(content=system), HumanMessage(content=human)],
            None,
            timeout,
        )
    except Exception as exc:  # noqa: BLE001 — draft failure fails open
        logger.warning("Router: fast-answer draft failed: %s", exc)
        return None
    from runtime.router.prompt import message_text

    text = (message_text(reply) or "").strip()
    return text or None


def fast_answer_node(state: dict, deps) -> dict:
    """Return the reply; record the turn so a later execution merges it."""
    reply = state.get("reply")
    if not reply:
        reply = _draft_reply(state, deps)
        if not reply:
            # Draft failed — let the execution answer properly instead.
            return {"decision": "execute", "flow_id": None, "fallback": "draft_failed"}
    try:
        append_turn(
            state["mission_id"],
            state["session_id"],
            turn_record(
                kind="fast",
                text=state.get("message_text") or "",
                message_id=state.get("message_id"),
                chat_id=state.get("chat_id") or "",
                flow_id=state.get("flow_id"),
                skill=state.get("skill_name"),
                at=_now_iso(),
                reply=reply,
                thread=thread_fields(state),
            ),
            client=_redis_client(deps),
        )
    except Exception as exc:  # noqa: BLE001 — the reply matters more
        logger.warning("Router: could not record fast turn: %s", exc)
    return {"reply": reply}


async def fast_answer_node_async(state: dict, deps) -> dict:
    """Async twin of :func:`fast_answer_node` (Phase E).

    The pending-store append is a sync Redis call, so it runs in a
    threadpool (same ``to_thread`` ceiling as the other Redis ops
    on this path).
    """
    reply = state.get("reply")
    if not reply:
        reply = await _draft_reply_async(state, deps)
        if not reply:
            return {"decision": "execute", "flow_id": None, "fallback": "draft_failed"}
    try:
        await asyncio.to_thread(
            append_turn,
            state["mission_id"],
            state["session_id"],
            turn_record(
                kind="fast",
                text=state.get("message_text") or "",
                message_id=state.get("message_id"),
                chat_id=state.get("chat_id") or "",
                flow_id=state.get("flow_id"),
                skill=state.get("skill_name"),
                at=_now_iso(),
                reply=reply,
                thread=thread_fields(state),
            ),
            client=_redis_client(deps),
        )
    except Exception as exc:  # noqa: BLE001 — the reply matters more
        logger.warning("Router: could not record fast turn: %s", exc)
    return {"reply": reply}


def _schedule_flush_real(
    mission_id: str, session_id: str, user_id: str | None, countdown: int
) -> None:
    from app.worker.tasks import flush_router_pending

    flush_router_pending.apply_async(
        args=[mission_id, session_id, user_id],
        countdown=countdown,
        queue="celery",
    )


def hold_node(state: dict, deps) -> dict:
    """Schedule the flush, then append the held turn."""
    config = state["router_config"]
    schedule = (
        getattr(deps, "schedule_flush", None) if deps is not None else None
    ) or _schedule_flush_real
    # Schedule FIRST: a broker failure raises here, before the turn is
    # appended, so the endpoint fail-opens to enqueue this turn once.
    schedule(
        state["mission_id"],
        state["session_id"],
        state.get("user_id"),
        int(config.hold_seconds),
    )
    count = append_turn(
        state["mission_id"],
        state["session_id"],
        turn_record(
            kind="held",
            text=state.get("message_text") or "",
            message_id=state.get("message_id"),
            chat_id=state.get("chat_id") or "",
            flow_id=state.get("flow_id"),
            skill=state.get("skill_name"),
            at=_now_iso(),
            thread=thread_fields(state),
        ),
        client=_redis_client(deps),
    )
    return {"pending_count": count}


async def hold_node_async(state: dict, deps) -> dict:
    """Async twin of :func:`hold_node` (Phase E).

    Schedule FIRST, then append — same order as the sync twin.
    Both the Celery ``apply_async`` publish and the Redis append
    are sync I/O, so both run in a threadpool.
    """
    config = state["router_config"]
    schedule = (
        getattr(deps, "schedule_flush", None) if deps is not None else None
    ) or _schedule_flush_real
    await asyncio.to_thread(
        schedule,
        state["mission_id"],
        state["session_id"],
        state.get("user_id"),
        int(config.hold_seconds),
    )
    count = await asyncio.to_thread(
        append_turn,
        state["mission_id"],
        state["session_id"],
        turn_record(
            kind="held",
            text=state.get("message_text") or "",
            message_id=state.get("message_id"),
            chat_id=state.get("chat_id") or "",
            flow_id=state.get("flow_id"),
            skill=state.get("skill_name"),
            at=_now_iso(),
            thread=thread_fields(state),
        ),
        client=_redis_client(deps),
    )
    return {"pending_count": count}


THREAD_KEYS = ("root_id", "parent_id", "thread_id")


def thread_fields(source: dict | None) -> dict:
    """The non-empty Lark thread ids of a state / turn record."""
    source = source or {}
    return {
        key: source[key]
        for key in THREAD_KEYS
        if isinstance(source.get(key), str) and source.get(key)
    }


def _prior_turn_entry(turn: dict) -> dict:
    entry: dict = {
        "role": "user",
        "text": turn.get("text") or "",
        "message_id": turn.get("message_id"),
        "at": turn.get("at"),
    }
    if turn.get("kind") == "fast" and turn.get("reply"):
        entry["assistant_reply"] = turn["reply"]
    return entry


def build_merged_input(
    state: dict,
    current_text: str,
    current_message_id: str | None,
    current_chat_id: str,
    flow_id: str | None,
    priors: list[dict],
    thread: dict | None = None,
) -> dict:
    """Merged execution input (§10.2): current turn in ``message``,
    older turns in ``router_prior_turns``, flow hint when executable.

    Phase 2 plumbing: when the router already determined the mission
    runtime (``resolve_mission`` wrote it into state), the SLIM record
    rides along under ``mission_runtime`` — identity + provenance
    only (see ``runtime.mission_runtime.slim_runtime_dict``). The
    full snapshot would blow the 8 KiB input cap; the slim record is
    what the mission graph's layer-2 gate reads (via
    ``get_mission_runtime``). Absent when the mission is undetermined
    — which is exactly what the layer-1 gate below checks for.
    """
    from runtime.mission_runtime import MISSION_RUNTIME_INPUT_KEY, slim_runtime_dict

    merged: dict = {
        "message": current_text,
        "chat_id": current_chat_id,
    }
    if state.get("chat_type"):
        merged["chat_type"] = state["chat_type"]
    sender = state.get("sender")
    if sender:
        merged["sender_id"] = sender
    if current_message_id:
        merged["message_id"] = current_message_id
    merged.update(thread_fields(state) if thread is None else thread_fields(thread))
    if priors:
        merged["router_prior_turns"] = [_prior_turn_entry(t) for t in priors]
    catalog = state.get("catalog") or {}
    if flow_id and catalog_flow_executable(catalog, flow_id):
        merged["router_flow"] = flow_id
    slim = slim_runtime_dict(state.get("mission_runtime"))
    if slim is not None:
        merged[MISSION_RUNTIME_INPUT_KEY] = slim
    return merged


def _mission_gate_blocked(state: dict) -> dict | None:
    """Layer-1 mission gate (phase 2, D5 tier 1) — runs in
    ``execute_node`` right before ``create_execution``.

    Tier 1 checks the MISSION is determined (``mission_resolved`` +
    a ``mission_runtime`` record naming it); tier 2 (E5,
    ``task_gate.check_task_confirmation``, already run in
    ``resolve_mission``) checks the FLOW + required fields. A blocked
    turn returns a clarify update — F1 default — and NO execution is
    created. This is defense in depth: the graph routes every
    ``execute`` through ``resolve_mission`` first, but a direct
    ``execute_node`` call (or a future edge change) must not be able
    to create an execution for an undetermined mission either.
    """
    from runtime.mission_runtime import mission_runtime_determined
    from runtime.router.resolve_mission import (
        _single_mission_catalog,
        mission_clarify_reply,
    )

    if state.get("mission_resolved") and mission_runtime_determined(state.get("mission_runtime")):
        return None
    logger.info(
        "Router execute blocked: mission undetermined (mission_resolved=%s, has_runtime=%s)",
        bool(state.get("mission_resolved")),
        state.get("mission_runtime") is not None,
    )
    return {
        "decision": "clarify",
        "mission_resolved": False,
        "mission_source": None,
        "mission_confidence": None,
        "reply": mission_clarify_reply(_single_mission_catalog(state)),
        "missing_info": ["mission"],
        "fallback": "mission_undetermined",
        "gate_blocked": "mission_undetermined",
        "execution_id": None,
        "duplicate_suppressed": False,
        "errors": list(state.get("errors") or []),
    }


def _fit_merged_input(merged: dict) -> dict:
    """Drop the oldest prior turns until the JSON fits Layer-1 (8192)."""
    while (
        len(json.dumps(merged, ensure_ascii=False)) > MAX_INPUT_JSON_BYTES
        and merged.get("router_prior_turns")
    ):
        merged["router_prior_turns"] = merged["router_prior_turns"][1:]
    return merged


def execute_node(state: dict, deps) -> dict:
    """Merge pending + current turn, dedupe, create one execution.

    The returned update always carries ``fallback`` + ``errors`` (E4):
    a fail-open execute must look different from normal traffic in
    both the log line and the endpoint response.
    """
    from app.services import execution_service

    try:
        pending = read_turns(
            state["mission_id"], state["session_id"], client=_redis_client(deps)
        )
    except Exception as exc:  # noqa: BLE001 — Redis down: current turn only
        logger.warning("Router: pending read failed at execute: %s", exc)
        pending = []
    if state.get("flush"):
        if not pending:
            return {
                "execution_id": None,
                "duplicate_suppressed": False,
                "fallback": state.get("fallback"),
                "errors": list(state.get("errors") or []),
            }
        current = pending[-1]
        priors = pending[:-1]
        current_text = current.get("text") or ""
        current_message_id = current.get("message_id")
        current_chat_id = current.get("chat_id") or state.get("chat_id") or ""
        flow_id = current.get("flow_id") or state.get("flow_id")
        thread = current.get("thread") or {}
    else:
        priors = pending
        current_text = state.get("message_text") or ""
        current_message_id = state.get("message_id")
        current_chat_id = state.get("chat_id") or ""
        flow_id = state.get("flow_id")
        thread = None
    merged = _fit_merged_input(
        build_merged_input(
            state,
            current_text,
            current_message_id,
            current_chat_id,
            flow_id,
            priors,
            thread=thread,
        )
    )
    # Layer-1 mission gate (phase 2, D5 tier 1): no execution for an
    # undetermined mission — clarify instead, before the dedupe marker
    # or any dispatch side effect.
    blocked = _mission_gate_blocked(state)
    if blocked is not None:
        return {**blocked, "merged_input": merged}
    marker_claimed = False
    marker_exists = False
    if current_message_id:
        try:
            marker_claimed = set_exec_marker(
                current_message_id, client=_redis_client(deps)
            )
            marker_exists = not marker_claimed
        except Exception as exc:  # noqa: BLE001 — marker is best-effort
            # Redis down: proceed WITHOUT the marker — a Redis failure
            # must never look like a duplicate.
            logger.warning("Router: exec marker set failed: %s", exc)
            marker_claimed = False
            marker_exists = False
    if marker_exists:
        # Another run already claimed this message (frame timeout race
        # or Lark redelivery) — do not create a second execution.
        # Pending stays for the next flush / turn; the live turn is
        # already being handled elsewhere.
        return {
            "merged_input": merged,
            "execution_id": None,
            "duplicate_suppressed": True,
            "fallback": state.get("fallback"),
            "errors": list(state.get("errors") or []),
        }
    try:
        execution, problems = execution_service.create_execution(
            deps.db,
            state["mission_id"],
            merged,
            session_id=state["session_id"],
            user_id=state.get("user_id"),
        )
    except Exception as exc:  # noqa: BLE001 — dispatch failure (broker down)
        if marker_claimed and current_message_id:
            try:
                del_exec_marker(current_message_id, client=_redis_client(deps))
            except Exception:  # noqa: BLE001
                pass
        raise RouterDispatchError(f"dispatch failed: {exc}") from exc
    if execution is None:
        if marker_claimed and current_message_id:
            try:
                del_exec_marker(current_message_id, client=_redis_client(deps))
            except Exception:  # noqa: BLE001
                pass
        raise RouterValidationError(problems)
    try:
        clear_turns(
            state["mission_id"], state["session_id"], client=_redis_client(deps)
        )
    except Exception as exc:  # noqa: BLE001 — a later flush may re-run
        logger.warning("Router: pending clear failed after execute: %s", exc)
    return {
        "merged_input": merged,
        "execution_id": execution.id,
        "duplicate_suppressed": False,
        "fallback": state.get("fallback"),
        "errors": list(state.get("errors") or []),
    }


async def execute_node_async(state: dict, deps) -> dict:
    """Async twin of :func:`execute_node` (Phase E, R4a).

    Same merge → dedupe-marker → create → clear flow. Redis ops run
    in a threadpool (sync client). The execution create goes
    straight to ``create_execution_async`` on an ``AsyncSession``
    (endpoint); on a sync ``Session`` (flush task, via the sync
    wrapper) it goes through the sync wrapper in a threadpool.
    """
    from app.services import execution_service

    try:
        pending = await asyncio.to_thread(
            read_turns,
            state["mission_id"],
            state["session_id"],
            client=_redis_client(deps),
        )
    except Exception as exc:  # noqa: BLE001 — Redis down: current turn only
        logger.warning("Router: pending read failed at execute: %s", exc)
        pending = []
    if state.get("flush"):
        if not pending:
            return {
                "execution_id": None,
                "duplicate_suppressed": False,
                "fallback": state.get("fallback"),
                "errors": list(state.get("errors") or []),
            }
        current = pending[-1]
        priors = pending[:-1]
        current_text = current.get("text") or ""
        current_message_id = current.get("message_id")
        current_chat_id = current.get("chat_id") or state.get("chat_id") or ""
        flow_id = current.get("flow_id") or state.get("flow_id")
        thread = current.get("thread") or {}
    else:
        priors = pending
        current_text = state.get("message_text") or ""
        current_message_id = state.get("message_id")
        current_chat_id = state.get("chat_id") or ""
        flow_id = state.get("flow_id")
        thread = None
    merged = _fit_merged_input(
        build_merged_input(
            state,
            current_text,
            current_message_id,
            current_chat_id,
            flow_id,
            priors,
            thread=thread,
        )
    )
    # Layer-1 mission gate (phase 2, D5 tier 1) — same check as the
    # sync twin, before the dedupe marker or any dispatch side effect.
    blocked = _mission_gate_blocked(state)
    if blocked is not None:
        return {**blocked, "merged_input": merged}
    marker_claimed = False
    marker_exists = False
    if current_message_id:
        try:
            marker_claimed = await asyncio.to_thread(
                set_exec_marker,
                current_message_id,
                client=_redis_client(deps),
            )
            marker_exists = not marker_claimed
        except Exception as exc:  # noqa: BLE001 — marker is best-effort
            logger.warning("Router: exec marker set failed: %s", exc)
            marker_claimed = False
            marker_exists = False
    if marker_exists:
        return {
            "merged_input": merged,
            "execution_id": None,
            "duplicate_suppressed": True,
            "fallback": state.get("fallback"),
            "errors": list(state.get("errors") or []),
        }
    try:
        db = deps.db if deps is not None else None
        if isinstance(db, AsyncSession):
            execution, problems = await execution_service.create_execution_async(
                db,
                state["mission_id"],
                merged,
                session_id=state["session_id"],
                user_id=state.get("user_id"),
            )
        else:
            execution, problems = await asyncio.to_thread(
                execution_service.create_execution,
                db,
                state["mission_id"],
                merged,
                session_id=state["session_id"],
                user_id=state.get("user_id"),
            )
    except Exception as exc:  # noqa: BLE001 — dispatch failure (broker down)
        if marker_claimed and current_message_id:
            try:
                await asyncio.to_thread(
                    del_exec_marker,
                    current_message_id,
                    client=_redis_client(deps),
                )
            except Exception:  # noqa: BLE001
                pass
        raise RouterDispatchError(f"dispatch failed: {exc}") from exc
    if execution is None:
        if marker_claimed and current_message_id:
            try:
                await asyncio.to_thread(
                    del_exec_marker,
                    current_message_id,
                    client=_redis_client(deps),
                )
            except Exception:  # noqa: BLE001
                pass
        raise RouterValidationError(problems)
    try:
        await asyncio.to_thread(
            clear_turns,
            state["mission_id"],
            state["session_id"],
            client=_redis_client(deps),
        )
    except Exception as exc:  # noqa: BLE001 — a later flush may re-run
        logger.warning("Router: pending clear failed after execute: %s", exc)
    return {
        "merged_input": merged,
        "execution_id": execution.id,
        "duplicate_suppressed": False,
        "fallback": state.get("fallback"),
        "errors": list(state.get("errors") or []),
    }
