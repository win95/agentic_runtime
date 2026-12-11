"""Sync-compat shim (Phase 5b, D1b)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session

from services.rag_mcp_server.db import new_async_engine

T = TypeVar("T")


# Bound to the dedicated loop below (see _get_loop). Never the shared
# ``async_engine`` (uvicorn loop). Creating the engine object is cheap
# and opens no connections; the pool binds to the dedicated loop on
# first checkout, which happens inside _run_with_session on that loop.
_shim_engine = new_async_engine()
_ShimSessionLocal = async_sessionmaker(
    bind=_shim_engine, autoflush=False, autocommit=False, expire_on_commit=False
)


_loop_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None


def _get_loop() -> asyncio.AbstractEventLoop:
    """Return the shim's persistent event loop, creating it on first use."""
    global _loop, _loop_thread
    with _loop_lock:
        if (
            _loop is not None
            and _loop.is_running()
            and _loop_thread is not None
            and _loop_thread.is_alive()
        ):
            return _loop
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(ready.set)
            loop.run_forever()

        thread = threading.Thread(
            target=_runner, daemon=True, name="sync-compat-loop"
        )
        thread.start()
        ready.wait()  # True only once the loop is actually running.
        _loop = loop
        _loop_thread = thread
        return loop


def run_sync(factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run ``factory()`` to completion on the shim's dedicated loop."""
    loop = _get_loop()

    async def _run() -> T:
        return await factory()

    future = asyncio.run_coroutine_threadsafe(_run(), loop)
    return future.result()


async def _run_with_session(
    fn: Callable[..., Coroutine[Any, Any, T]], args: tuple, kwargs: dict
) -> T:
    """Run async service ``fn`` on a fresh ``AsyncSession``, then close it."""
    session: AsyncSession = _ShimSessionLocal()
    try:
        return await fn(session, *args, **kwargs)
    finally:
        await session.close()


def _reattach_one(db: Session, value: Any) -> Any:
    """Re-attach one mapped instance to the caller's session, cleanly."""
    try:
        state = sa_inspect(value)
    except Exception:  # noqa: BLE001 — not a mapped instance
        return value
    if state is None or getattr(state, "mapper", None) is None:
        return value
    identity = state.identity
    if not identity:
        return value
    pk = identity[0] if len(identity) == 1 else identity
    existing = db.get(type(value), pk)
    if existing is None:
        return value
    # Re-read the async-committed state. When the instance was already
    # in the caller's identity map this also clears the stale
    # pre-call attributes (e.g. a QUEUED execution the async impl
    # just claimed as RUNNING). A pending caller-side change to the
    # same row is overwritten — same caveat as the uncommitted-state
    # note above: commit caller state before calling the service.
    db.refresh(existing)
    return existing


def _reattach(db: Any, value: Any) -> Any:
    """Re-attach ORM objects in ``value`` to the caller's sync session."""
    if not isinstance(db, Session):
        return value
    if isinstance(value, dict):
        return {key: _reattach(db, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_reattach(db, item) for item in value]
    if isinstance(value, tuple):
        return tuple(_reattach(db, item) for item in value)
    return _reattach_one(db, value)


def run_sync_service(
    fn: Callable[..., Coroutine[Any, Any, T]],
    db: Any,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Sync entry point for one async service implementation."""
    result = run_sync(lambda: _run_with_session(fn, args, kwargs))
    return _reattach(db, result)
