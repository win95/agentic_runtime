"""Session sandbox backend for a run (docs/sandbox.md)."""

from __future__ import annotations

import asyncio
import logging
import time

from runtime import ports

logger = logging.getLogger(__name__)


async def resolve_sandbox_backend_async(
    *, session_id: str, agent_id: str, mission_id: str, execution_config: dict, label: str
):
    """The session's sandbox backend, or None (best-effort, never raises).

    One sandbox per session: the server-side sandbox persists and the
    next run re-attaches by id. A missing server, a dead sandbox or a
    disabled switch returns None and the caller falls back to the
    in-memory backend.
    """
    try:
        from infra.db import AsyncSessionLocal
        sandbox_service = ports.sandboxes()

        _sdb = AsyncSessionLocal()
        try:
            return await sandbox_service.resolve_session_sandbox_async(
                _sdb,
                session_id=session_id,
                agent_id=agent_id,
                mission_id=mission_id,
                execution_config=execution_config,
            )
        finally:
            await _sdb.close()
    except Exception as exc:  # noqa: BLE001 — sandbox never breaks a run
        logger.warning("%s unavailable: %s", label, exc)
        return None


async def begin_run_export_async(backend) -> float:
    """Mark the start of this run's file export window; returns its time.

    The clock-skew probe runs a sandbox command (sync SDK I/O): await
    the async variant, or run the sync begin off-loop for a backend
    without one.
    """
    started_at = time.time()
    begin_async = getattr(backend, "begin_run_export_async", None)
    if callable(begin_async):
        await begin_async(started_at)
    else:
        begin = getattr(backend, "begin_run_export", None)
        if callable(begin):
            await asyncio.to_thread(begin, started_at)
    return started_at
