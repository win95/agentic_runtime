"""Execution streaming — SSE lifecycle stream + read mapping."""

from __future__ import annotations

import json
import time

from app.core.db import SessionLocal
from app.schemas.execution import ExecutionRead
from app.services import execution_service
from runtime.events import (
    HEARTBEAT_INTERVAL_SECONDS,
    MAX_STREAM_SECONDS,
    TERMINAL_STATUSES,
    build_event,
    subscribe_execution_events,
)
from runtime.execution_error_public import sanitize_from_execution


def execution_to_read(execution) -> ExecutionRead:
    return ExecutionRead(
        execution_id=execution.id,
        mission_id=execution.mission_id,
        mission_version=execution.mission_version,
        agent_id=execution.agent_id,
        agent_version=execution.agent_version,
        agent_version_drift=execution.agent_version_drift,
        session_id=execution.session_id,
        user_id=execution.user_id,
        status=execution.status,
        error=sanitize_from_execution(execution),
        created_at=execution.created_at,
        started_at=execution.started_at,
        finished_at=execution.finished_at,
    )


def _sse_event(payload: dict) -> str:
    return f"event: status\ndata: {json.dumps(payload)}\n\n"


def execution_event_stream(
    execution_id: str,
    *,
    max_stream_seconds: float = MAX_STREAM_SECONDS,
    heartbeat_interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
):
    """Yield SSE events for one execution until it ends or times out."""
    db = SessionLocal()
    pubsub = None
    try:
        last_status = None
        execution = execution_service.get_execution(db, execution_id)
        if execution is not None:
            last_status = execution.status
            if last_status in TERMINAL_STATUSES:
                yield _sse_event(
                    build_event("status", execution_id, status=last_status)
                )
                return
            if last_status == "INTERRUPTED":
                result = execution_service.get_execution_result(db, execution_id)
                interrupt = (result.output or {}).get("interrupt") or {}
                yield _sse_event(
                    build_event(
                        "status", execution_id, status=last_status,
                        interrupt=interrupt,
                    )
                )
                return
        elif last_status is None:
            # Execution vanished after the ownership check — treat as
            # terminal rather than streaming forever.
            return
        pubsub = subscribe_execution_events(execution_id)
        deadline = time.monotonic() + max_stream_seconds
        last_heartbeat = time.monotonic()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if pubsub is not None:
                try:
                    message = pubsub.get_message(timeout=min(1.0, remaining))
                except Exception:  # noqa: BLE001 — Redis died mid-stream
                    try:
                        pubsub.close()
                    except Exception:  # noqa: BLE001 — best effort
                        pass
                    pubsub = None
                    message = None
                if message is not None and message.get("type") == "message":
                    payload = json.loads(message["data"])
                    yield _sse_event(payload)
                    if payload.get("status") in TERMINAL_STATUSES:
                        return
                    last_status = payload.get("status") or last_status
                else:
                    # No message this tick — re-read the row so a
                    # publish lost to a Redis hiccup still surfaces.
                    db.expire_all()
                    execution = execution_service.get_execution(db, execution_id)
                    if execution is not None and execution.status != last_status:
                        last_status = execution.status
                        extra: dict = {}
                        if last_status == "INTERRUPTED":
                            result = execution_service.get_execution_result(
                                db, execution_id
                            )
                            extra["interrupt"] = (
                                (result.output or {}).get("interrupt") or {}
                            )
                        yield _sse_event(
                            build_event(
                                "status", execution_id, status=last_status, **extra
                            )
                        )
                        if last_status in TERMINAL_STATUSES:
                            return
            else:
                time.sleep(min(1.0, remaining))
                db.expire_all()
                execution = execution_service.get_execution(db, execution_id)
                if execution is not None and execution.status != last_status:
                    last_status = execution.status
                    extra = {}
                    if last_status == "INTERRUPTED":
                        result = execution_service.get_execution_result(
                            db, execution_id
                        )
                        extra["interrupt"] = (
                            (result.output or {}).get("interrupt") or {}
                        )
                    yield _sse_event(
                        build_event(
                            "status", execution_id, status=last_status, **extra
                        )
                    )
                    if last_status in TERMINAL_STATUSES:
                        return
            if time.monotonic() - last_heartbeat >= heartbeat_interval_seconds:
                last_heartbeat = time.monotonic()
                yield ": ping\n\n"
    finally:
        if pubsub is not None:
            try:
                pubsub.close()
            except Exception:  # noqa: BLE001 — best effort
                pass
        db.close()
