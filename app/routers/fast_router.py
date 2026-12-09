"""Fast pre-worker router — POST /router/route.

Service-key only (the frame calls it). Invokes the router graph
in-process (API process, no worker, no execution) and returns one of
``fast_answer`` / ``hold`` / ``execute``. Fail-open: any router
failure falls back to a direct enqueue with the same input
``POST /executions`` would receive — the router is an optimization,
never a gate.

Phase 5b: the endpoint is ``async``. The mission read, the fallback
enqueue and the fast-answer history write go through the async
services — except the two test patch points, which keep resolving at
their old names (see below). Phase E: the router graph itself is
async runtime code (``runtime/router``): the endpoint awaits
``_invoke_router_graph`` directly on its ``AsyncSession`` — no
threadpool, no sync ``SessionLocal``. The graph's nodes use the async
service impls on that session; the sync ``run_mission``-style wrapper
for the graph lives in ``runtime.router`` (``invoke_router_graph_sync``)
for the flush Celery task. The P1 fast-answer history write still
goes through the sync ``record_fast_answer_turn`` name via
``run_sync`` (its patch point in ``test_router_fast_answer_history``);
the shim runs that write on its own loop.

D5 documented exception: this module imports
``runtime.harness.registry`` (``effective_harness_async``),
``runtime.router`` (``RouterDeps``, ``build_router_graph``,
``initial_state``), ``runtime.router.errors``, ``runtime.router.metrics``
(E3 call recording), ``runtime.tracing``
and ``runtime.security`` — the app -> runtime imports are allowed
(the router graph, harness config, tracing and input validation live
in ``runtime/``). No NEW cross-boundary imports were added in Phase 5b.
Phase 1 (mission_runtime, 2026-12-08) adds ``runtime.router.metrics``
only — same area as the router graph import above.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Literal

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.core.exceptions import raise_mapped
from app.core.rate_limit import check_router_rate_limit
from app.core.security import require_api_key
from app.dependencies import get_mission_service, get_router_service
from app.services import execution_service, mission_service
from runtime.harness.registry import effective_harness_async
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.errors import RouterDispatchError, RouterValidationError
from runtime.router.metrics import record_router_call
from runtime.security import is_valid_session_id
from runtime.tracing import mlflow_router_trace, set_router_trace_result

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/router",
    tags=["router"],
    dependencies=[Depends(require_api_key)],
)


class RouterMessage(BaseModel):
    text: str
    message_id: str | None = None
    chat_id: str
    chat_type: str | None = None
    root_id: str | None = None
    # Lark thread shape (frame passes them when the event has them).
    parent_id: str | None = None
    thread_id: str | None = None


class RouteRequest(BaseModel):
    mission_id: str
    channel: Literal["lark", "guest", "api"]
    session_id: str
    user_id: str | None = None
    message: RouterMessage
    sender: dict = {}
    # Card action carrying its mission (phase 1: resolve_mission rules
    # resolve it without a model call). Card actions still arrive via
    # their own path today (F6 undecided) — this field activates when
    # they are routed through here.
    card_action: dict | None = None


async def _enqueue_fallback(router_svc, *, mission_id, session_id, user_id, input_data, fallback):
    """Fail-open enqueue, mapping the service's domain errors to HTTP.

    ``router_service.enqueue_fallback`` raises ``DispatchFailedError``
    (→ 502) / ``FallbackInvalidInputError`` (→ 422); ``raise_mapped``
    converts them, byte-identical to the ``HTTPException``s the
    service raised before Phase 6. Unknown exceptions pass through
    unchanged (``raise_mapped`` re-raises them).
    """
    try:
        return await router_svc.enqueue_fallback(
            mission_id=mission_id,
            session_id=session_id,
            user_id=user_id,
            input_data=input_data,
            fallback=fallback,
        )
    except Exception as exc:  # noqa: BLE001 — map domain errors, pass others through
        raise_mapped(exc)


def _execution_input(req: RouteRequest) -> dict:
    """The same input POST /executions would receive for this turn."""
    data: dict = {
        "message": req.message.text,
        "chat_id": req.message.chat_id,
    }
    if req.message.chat_type:
        data["chat_type"] = req.message.chat_type
    if req.sender:
        data["sender_id"] = req.sender
    if req.message.message_id:
        data["message_id"] = req.message.message_id
    for key in ("root_id", "parent_id", "thread_id"):
        value = getattr(req.message, key, None)
        if value:
            data[key] = value
    return data


async def _invoke_router_graph(
    req: RouteRequest,
    mission_dict: dict,
    router_config,
    started: float,
    db: AsyncSession,
) -> dict:
    """Invoke the async router graph on the endpoint's event loop.

    Phase E: the graph's nodes are ``async def`` — ``ainvoke`` awaits
    them directly, no threadpool. ``deps.db`` is the endpoint's
    ``AsyncSession``, so the nodes use the async service impls
    (history load, version resolve, execution create) on that
    session. ``mlflow_router_trace`` / ``set_router_trace_result`` /
    ``build_router_graph`` resolve as module globals here, so the
    test patches on ``app.routers.fast_router`` still apply.
    """
    deps = RouterDeps(db=db)
    state = initial_state(
        mission_id=req.mission_id,
        mission=mission_dict,
        router_config=router_config,
        session_id=req.session_id,
        message_text=req.message.text,
        chat_id=req.message.chat_id,
        channel=req.channel,
        user_id=req.user_id,
        message_id=req.message.message_id,
        chat_type=req.message.chat_type,
        root_id=req.message.root_id,
        parent_id=req.message.parent_id,
        thread_id=req.message.thread_id,
        sender=req.sender,
        card_action=req.card_action,
    )
    # One MLflow trace per router turn (fast_answer included —
    # the trace is opened here, not on the model call, so a
    # rules-only turn still gets one). The decision is recorded
    # on the trace before the context exits.
    with mlflow_router_trace(req.session_id, req.mission_id) as trace_span:
        final = await build_router_graph(deps).ainvoke(state)
        set_router_trace_result(
            trace_span,
            decision=final.get("decision") or "",
            flow_id=final.get("flow_id"),
            execution_id=final.get("execution_id"),
            ms=(time.monotonic() - started) * 1000,
        )
    return final


def _record_route(started: float, final: dict, fallback: str | None = None) -> None:
    """E3: record one router call (structured log + in-memory aggregate).

    Never raises — measurement must not break routing.
    """
    try:
        record_router_call(
            decision=final.get("decision") or "execute",
            latency_ms=(time.monotonic() - started) * 1000,
            prompt_tokens_est=final.get("router_prompt_tokens_est") or 0,
            fallback=fallback if fallback is not None else final.get("fallback"),
            mission_source=final.get("mission_source"),
            mission_resolved=final.get("mission_resolved"),
        )
    except Exception as exc:  # noqa: BLE001 — measurement never breaks routing
        logger.warning("Router metrics record failed: %s", exc)


@router.post("/route")
async def route(
    req: RouteRequest,
    db: AsyncSession = Depends(get_async_db),
    mission_svc: SimpleNamespace = Depends(get_mission_service),
    router_svc: SimpleNamespace = Depends(get_router_service),
) -> dict:
    started = time.monotonic()
    mission = await mission_svc.get_mission(req.mission_id)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found")
    if not is_valid_session_id(req.session_id):
        raise HTTPException(status_code=422, detail="Invalid session_id")
    router_config = (await effective_harness_async(
        mission.id, mission.execution_config
    )).router
    if not router_config.enabled:
        _record_route(started, {"decision": "execute"}, fallback="router_disabled")
        return await _enqueue_fallback(
            router_svc,
            mission_id=req.mission_id,
            session_id=req.session_id,
            user_id=req.user_id,
            input_data=_execution_input(req),
            fallback="router_disabled",
        )
    if not check_router_rate_limit(req.mission_id):
        _record_route(started, {"decision": "execute"}, fallback="router_rate_limited")
        return await _enqueue_fallback(
            router_svc,
            mission_id=req.mission_id,
            session_id=req.session_id,
            user_id=req.user_id,
            input_data=_execution_input(req),
            fallback="router_rate_limited",
        )
    mission_dict = mission_service.mission_to_dict(mission)
    try:
        final = await _invoke_router_graph(
            req, mission_dict, router_config, started, db
        )
    except RouterValidationError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid execution input: {exc.problems}"
        ) from exc
    except RouterDispatchError as exc:
        raise HTTPException(
            status_code=502, detail=f"dispatch failed: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — fail-open, never a gate
        logger.warning(
            "Router graph failed, falling back to enqueue: %s", exc, exc_info=True
        )
        _record_route(
            started, {"decision": "execute"}, fallback=f"router_error: {exc}"
        )
        return await _enqueue_fallback(
            router_svc,
            mission_id=req.mission_id,
            session_id=req.session_id,
            user_id=req.user_id,
            input_data=_execution_input(req),
            fallback=f"router_error: {exc}",
        )
    decision = final.get("decision")
    # E3: one structured record per routed turn. E4: the log line
    # carries fallback + errors, so a fail-open execute looks
    # different from normal traffic.
    _record_route(started, final)
    logger.info(
        "router route mission=%s session=%s decision=%s execution_id=%s "
        "flow=%s ms=%.0f fallback=%s errors=%s",
        req.mission_id,
        req.session_id,
        decision,
        final.get("execution_id"),
        final.get("flow_id"),
        (time.monotonic() - started) * 1000,
        final.get("fallback"),
        final.get("errors") or [],
    )
    if decision in ("fast_answer", "clarify"):
        try:
            # P1 (2026-12-04): record the turn in session history so the
            # next turn's router and agent can see it. Best-effort —
            # the helper never raises, and this guard is a second layer
            # so a history write can never break a reply.
            # Public sync name (tests patch
            # ``execution_service.record_fast_answer_turn``); run
            # off-loop in a threadpool. The mission's attributes are
            # touched here, on the endpoint thread, before the row
            # crosses into the worker thread.
            _ = (mission.id, mission.version, mission.agent_id)
            await run_sync(
                lambda: execution_service.record_fast_answer_turn(
                    db,
                    mission=mission,
                    session_id=req.session_id,
                    user_id=req.user_id,
                    message_id=req.message.message_id,
                    message_text=req.message.text,
                    reply=final.get("reply") or "",
                    chat_id=req.message.chat_id,
                )
            )
        except Exception as exc:  # noqa: BLE001 — history is best-effort
            logger.warning("Could not record fast_answer turn: %s", exc)
        return {
            "action": "fast_answer",
            "reply": final.get("reply") or "",
            "fallback": final.get("fallback"),
            "errors": list(final.get("errors") or []),
        }
    if decision == "hold":
        return {
            "action": "hold",
            "pending_turns": final.get("pending_count") or 0,
            "flush_in_seconds": int(router_config.hold_seconds),
        }
    return {
        "action": "execute",
        "execution_id": final.get("execution_id"),
        "flow": final.get("flow_id"),
        "duplicate_suppressed": bool(final.get("duplicate_suppressed")),
        "fallback": final.get("fallback"),
        "errors": list(final.get("errors") or []),
    }
