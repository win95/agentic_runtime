"""Sync-compat shim (Phase 5b, D1b).

The service layer is async (``AsyncSession`` + the async repositories
from Phase 5a), but ``runtime/``, the worker, ``seeds/`` and ``scripts/``
— and the tests — still call the services synchronously. Every public
service function therefore keeps its sync name + signature as a thin
wrapper around the async implementation (``<name>_async``); this module
is the one mechanism all wrappers use to run the async code.

Why ONE persistent worker thread (not a new thread + ``asyncio.run``
per call, the pre-fix behaviour): every ``asyncio.run`` creates a
brand-new event loop, and the asyncpg pool is bound to the loop that
created its connections — so the second ``run_sync`` call failed with
a "different loop" error because the pooled connection belonged to
the first call's (now closed) loop. One loop for the whole process,
running forever on one dedicated daemon thread, means the pool is
always used from the loop that created it. The same reason is why
the shim has its OWN engine/pool (``_ShimSessionLocal`` below) instead
of sharing the process-wide ``async_engine``: that engine is used by
the async API path on the uvicorn loop, and sharing one pool across
two loops is the same bug. The shim's pool is only ever used from
the dedicated loop; the API's pool only from the uvicorn loop.

Why the session is created inside the worker thread: an
``AsyncSession`` (and the coroutine driving it) must be created on the
thread whose loop will run it. The wrapper therefore passes a
``factory`` — a zero-arg callable that builds the coroutine — and the
factory is invoked inside the worker thread, so both the
``AsyncSession`` and the coroutine are born on the worker's
loop. Callers must NOT create the session (or the coroutine) in their
own thread and hand it over.

The wrapper's fresh ``AsyncSession`` reads the SAME database the
caller seeded: both engines share one in-memory SQLite database via
the shared-cache URI (``app.core.db``) in tests, and the same Postgres
database in production. One caveat: the fresh session cannot see
UNCOMMITTED state on the caller's sync session (a row the caller
``add()``-ed but did not ``commit()`` is invisible across connections
— verified by the Phase 5b shared-cache probe). Services commit at
the same points as before, so committed caller state is always
visible; a caller that needs the service to see its pending rows must
commit first. No wrapper commits the caller's session for it — a read
must never commit the caller's pending work.

Returned objects are RE-ATTACHED to the caller's session
(``_reattach`` below): the async implementation's objects belong to
its own (closed) session, so without this a caller that mutates a
returned row and commits, or calls ``db.refresh(returned)``, gets
``InvalidRequestError: Instance is not persistent within this
Session``. The re-attach is ``db.get`` + ``db.refresh`` (NOT
``db.merge`` — merge marks the instance dirty and breaks conftest's
teardown with ``StaleDataError``), which reproduces the pre-5b
semantics: the returned object is the caller's session's instance,
carrying the async-committed state, and clean. This only applies to
sync ``Session`` callers; routers pass an ``AsyncSession`` (no
re-attach possible there and unneeded — the endpoint only reads
attributes for the response).
"""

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


# --- The shim's own engine/pool -----------------------------------------
# Bound to the dedicated loop below (see _get_loop). Never the shared
# ``async_engine`` (uvicorn loop). Creating the engine object is cheap
# and opens no connections; the pool binds to the dedicated loop on
# first checkout, which happens inside _run_with_session on that loop.
_shim_engine = new_async_engine()
_ShimSessionLocal = async_sessionmaker(
    bind=_shim_engine, autoflush=False, autocommit=False, expire_on_commit=False
)


# --- One persistent event loop on one dedicated daemon thread ------------
_loop_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None


def _get_loop() -> asyncio.AbstractEventLoop:
    """Return the shim's persistent event loop, creating it on first use.

    One loop for the whole process, running forever on one dedicated
    daemon thread. Every ``run_sync`` call schedules its coroutine onto
    this loop (``run_coroutine_threadsafe``), so the asyncpg pool is
    always used from the loop that created it. A fresh loop per call
    (the old behaviour) made the second call fail with a "different
    loop" error. Guarded by a lock and a liveness check so a dead
    thread/closed loop (e.g. after a fork) is recreated on next use.
    """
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
    """Run ``factory()`` to completion on the shim's dedicated loop.

    ``factory`` is invoked INSIDE the loop thread (via the ``_run``
    wrapper), so the coroutine it returns — and any ``AsyncSession``
    it creates — belong to that thread's loop. Exceptions (including
    ``asyncio.CancelledError``) propagate to the caller unchanged.
    The call blocks until the coroutine finishes, so it is fully
    synchronous from the caller's point of view. Thread-safe: any
    number of caller threads may call this concurrently; the loop
    serialises the coroutines.
    """
    loop = _get_loop()

    async def _run() -> T:
        return await factory()

    future = asyncio.run_coroutine_threadsafe(_run(), loop)
    return future.result()


async def _run_with_session(
    fn: Callable[..., Coroutine[Any, Any, T]], args: tuple, kwargs: dict
) -> T:
    """Run async service ``fn`` on a fresh ``AsyncSession``, then close it.

    The session comes from the shim's OWN pool (``_ShimSessionLocal``),
    which is only ever used from the dedicated loop — never the shared
    ``async_engine`` (uvicorn loop). Returned ORM objects are detached
    but fully loaded (``expire_on_commit=False``), so callers can read
    their attributes after the wrapper returns — exactly as with the
    old sync services, whose objects outlived the call.
    ``run_sync_service`` re-attaches them to the caller's session
    before returning (see ``_reattach``).
    """
    session: AsyncSession = _ShimSessionLocal()
    try:
        return await fn(session, *args, **kwargs)
    finally:
        await session.close()


def _reattach_one(db: Session, value: Any) -> Any:
    """Re-attach one mapped instance to the caller's session, cleanly.

    Returns the caller's-session instance carrying the async-committed
    state, or the value unchanged when it is not a mapped instance, has
    no primary key yet (transient), or its row no longer exists
    (deleted by the operation).

    The re-attach is ``db.get`` + ``db.refresh`` — NOT ``db.merge``:
    ``merge`` copies the detached state onto the persistent instance
    and marks it DIRTY, so the caller's next commit would flush an
    UPDATE for a row the caller never changed — and conftest's
    teardown (raw ``table.delete()`` + commit) then fails with
    ``StaleDataError`` because the row is already gone. ``get`` +
    ``refresh`` leaves the instance persistent, fresh AND clean, so
    the caller can mutate/commit/refresh it exactly as before.
    """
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
    """Re-attach ORM objects in ``value`` to the caller's sync session.

    Only applies when ``db`` is a sync ``Session``. Routers pass an
    ``AsyncSession`` (no merge possible there — and unneeded, the
    endpoint only reads attributes). Containers are rebuilt with their
    ORM members re-attached (``create_execution`` returns a tuple,
    ``get_session_summary`` nests executions in a dict).
    """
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
    """Sync entry point for one async service implementation.

    ``fn`` is the ``<name>_async`` implementation (takes the session
    as its first argument); ``db`` is the caller's session — passed so
    returned ORM objects can be re-attached to it (see ``_reattach``)
    — and ``*args``/``**kwargs`` are the service's remaining
    arguments. The async work runs on a fresh ``AsyncSession`` in a
    worker thread (see ``run_sync``). ``db`` may be an ``AsyncSession``
    (routers — reattachment is skipped) or ``None`` (callers with no
    session, e.g. the sandbox recreate callback).
    """
    result = run_sync(lambda: _run_with_session(fn, args, kwargs))
    return _reattach(db, result)
