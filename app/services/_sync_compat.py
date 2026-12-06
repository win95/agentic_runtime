"""Sync-compat shim (Phase 5b, D1b).

The service layer is async (``AsyncSession`` + the async repositories
from Phase 5a), but ``runtime/``, the worker, ``seeds/`` and ``scripts/``
— and the tests — still call the services synchronously. Every public
service function therefore keeps its sync name + signature as a thin
wrapper around the async implementation (``<name>_async``); this module
is the one mechanism all wrappers use to run the async code.

Why a worker thread (not bare ``asyncio.run``): ``asyncio.run`` raises
``RuntimeError`` when the calling thread already runs an event loop,
and some sync callers DO run inside one — the SSE generator runs in a
threadpool under an async endpoint, and ``runtime/`` code can be
invoked from async contexts. Spawning a dedicated worker thread with
its own fresh loop works from every caller: no loop, a running loop,
or another thread.

Why the session is created inside the worker thread: an
``AsyncSession`` (and the coroutine driving it) must be created on the
thread whose loop will run it. The wrapper therefore passes a
``factory`` — a zero-arg callable that builds the coroutine — and the
factory is invoked inside the worker thread, so both the
``AsyncSessionLocal()`` and the coroutine are born on the worker's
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
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.core.db import AsyncSessionLocal

T = TypeVar("T")


def run_sync(factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run ``factory()`` to completion on a worker thread's own loop.

    ``factory`` is invoked INSIDE the worker thread, so the coroutine
    it returns — and any ``AsyncSession`` it creates — belong to that
    thread's loop. Exceptions (including ``asyncio.CancelledError``)
    propagate to the caller unchanged. The worker thread is joined
    before returning, so the call is fully synchronous.
    """
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["value"] = asyncio.run(factory())
        except BaseException as exc:  # noqa: BLE001 — re-raised below
            outcome["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


async def _run_with_session(
    fn: Callable[..., Coroutine[Any, Any, T]], args: tuple, kwargs: dict
) -> T:
    """Run async service ``fn`` on a fresh ``AsyncSession``, then close it.

    Returned ORM objects are detached but fully loaded
    (``AsyncSessionLocal`` has ``expire_on_commit=False``), so callers
    can read their attributes after the wrapper returns — exactly as
    with the old sync services, whose objects outlived the call.
    ``run_sync_service`` re-attaches them to the caller's session
    before returning (see ``_reattach``).
    """
    session: AsyncSession = AsyncSessionLocal()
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
