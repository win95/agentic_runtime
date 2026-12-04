"""Fast pre-worker router — POST /router/route.

Service-key only (the frame calls it). Invokes the router graph
in-process (API process, no worker, no execution) and returns one of
``fast_answer`` / ``hold`` / ``execute``. Fail-open: any router
failure falls back to a direct enqueue with the same input
``POST /executions`` would receive — the router is an optimization,
never a gate.
"""

from __future__ import annotations

import logging
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.db import get_db
from app.core.rate_limit import check_router_rate_limit
from app.core.security import require_api_key
from app.services import execution_service, mission_service
from runtime.harness.registry import effective_harness
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.errors import RouterDispatchError, RouterValidationError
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


def _enqueue_fallback(db: Session, req: RouteRequest, *, fallback: str) -> dict:
    """Fail-open: enqueue directly, like the frame does today."""
    try:
        execution, problems = execution_service.create_execution(
            db,
            req.mission_id,
            _execution_input(req),
            session_id=req.session_id,
            user_id=req.user_id,
        )
    except Exception as exc:  # noqa: BLE001 — broker down etc.
        raise HTTPException(
            status_code=502, detail=f"dispatch failed: {exc}"
        ) from exc
    if execution is None:
        raise HTTPException(
            status_code=422, detail=f"Invalid execution input: {problems}"
        )
    # The router trace (LangSmith metadata/tags) carries session_id +
    # mission_id but no execution_id (none exists yet at model-call
    # time) — this log line is what links the router decision to the
    # execution it created.
    logger.info(
        "router fallback mission=%s session=%s execution_id=%s fallback=%s",
        req.mission_id,
        req.session_id,
        execution.id,
        fallback,
    )
    return {
        "action": "execute",
        "execution_id": execution.id,
        "fallback": fallback,
    }


@router.post("/route")
def route(req: RouteRequest, db: Session = Depends(get_db)) -> dict:
    started = time.monotonic()
    mission = mission_service.get_mission(db, req.mission_id)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found")
    if not is_valid_session_id(req.session_id):
        raise HTTPException(status_code=422, detail="Invalid session_id")
    router_config = effective_harness(
        mission.id, mission.execution_config
    ).router
    if not router_config.enabled:
        return _enqueue_fallback(db, req, fallback="router_disabled")
    if not check_router_rate_limit(req.mission_id):
        return _enqueue_fallback(db, req, fallback="router_rate_limited")
    mission_dict = mission_service.mission_to_dict(mission)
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
    )
    try:
        # One MLflow trace per router turn (fast_answer included —
        # the trace is opened here, not on the model call, so a
        # rules-only turn still gets one). The decision is recorded
        # on the trace before the context exits.
        with mlflow_router_trace(req.session_id, req.mission_id) as trace_span:
            final = build_router_graph(deps).invoke(state)
            set_router_trace_result(
                trace_span,
                decision=final.get("decision") or "",
                flow_id=final.get("flow_id"),
                execution_id=final.get("execution_id"),
                ms=(time.monotonic() - started) * 1000,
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
        return _enqueue_fallback(db, req, fallback=f"router_error: {exc}")
    decision = final.get("decision")
    logger.info(
        "router route mission=%s session=%s decision=%s execution_id=%s "
        "flow=%s ms=%.0f",
        req.mission_id,
        req.session_id,
        decision,
        final.get("execution_id"),
        final.get("flow_id"),
        (time.monotonic() - started) * 1000,
    )
    if decision in ("fast_answer", "clarify"):
        try:
            # P1 (2026-12-04): record the turn in session history so the
            # next turn's router and agent can see it. Best-effort —
            # the helper never raises, and this guard is a second layer
            # so a history write can never break a reply.
            execution_service.record_fast_answer_turn(
                db,
                mission=mission,
                session_id=req.session_id,
                user_id=req.user_id,
                message_id=req.message.message_id,
                message_text=req.message.text,
                reply=final.get("reply") or "",
                chat_id=req.message.chat_id,
            )
        except Exception as exc:  # noqa: BLE001 — history is best-effort
            logger.warning("Could not record fast_answer turn: %s", exc)
        return {"action": "fast_answer", "reply": final.get("reply") or ""}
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
    }
