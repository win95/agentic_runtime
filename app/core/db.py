"""Database engine / session.

PostgreSQL in production (see DATABASE_URL). SQLite is supported for tests
only — detected by URL scheme and run with a StaticPool so an in-memory DB
is shared across sessions in the same process.

Phase 5a (D1/D2): the async side lives alongside the sync side. The API
will move to ``AsyncSession`` (``async_engine`` / ``AsyncSessionLocal`` /
``get_async_db``); ``runtime/`` + the worker keep the sync
``SessionLocal`` shim on the same schema. The sync engine,
``SessionLocal``, sync ``get_db`` and ``init_db`` are unchanged.

Phase 5b (D1a/D1b): an in-memory SQLite URL (``sqlite://`` or
``sqlite:///:memory:``) is rewritten — for BOTH engines — to ONE
shared-cache URI (``file:agentic_runtime_shared?mode=memory&cache=shared``).
Without this the sync engine (pysqlite) and the async engine
(aiosqlite) each open a *private* in-memory database, so a row seeded
through the sync session (what every test does via ``db_session``) is
invisible to the async session (what every converted endpoint and
every sync-compat wrapper reads through), and vice versa. With the
shared-cache URI every connection in the process sees the same
database. File-backed SQLite URLs are NOT rewritten (the file is
already shared); Postgres URLs are untouched. The database lives as
long as one pooled connection stays open; both engines use StaticPool,
so their single connections keep it alive for the process lifetime.

Phase 6: dead ``get_session()`` removed (zero callers repo-wide,
verified by grep); ``SessionLocal()`` / ``get_db()`` are the sync
entry points.
"""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.models.base import Base

# In-memory SQLite database name shared by the sync and async engines
# (Phase 5b). Shared-cache databases are per-process: two processes
# (e.g. dev server + pytest) never see each other's rows, exactly as
# with the private ``:memory:`` databases this replaces.
_SHARED_MEMORY_SQLITE_NAME = "agentic_runtime_shared"


def _shared_memory_sqlite_url(url: str) -> str:
    """Rewrite an in-memory SQLite URL to the shared-cache URI.

    ``sqlite://`` / ``sqlite:///:memory:`` (and the
    ``sqlite+aiosqlite://`` equivalents) become
    ``<scheme>:///file:agentic_runtime_shared?mode=memory&cache=shared&uri=true``.
    Any other URL — a file-backed SQLite URL, Postgres, anything else —
    is returned unchanged.
    """
    scheme, sep, rest = url.partition("://")
    if sep != "://" or scheme not in ("sqlite", "sqlite+aiosqlite"):
        return url
    path = rest.split("?", 1)[0]
    if path not in ("", ":memory:", "/:memory:"):
        return url
    return (
        f"{scheme}:///file:{_SHARED_MEMORY_SQLITE_NAME}"
        "?mode=memory&cache=shared&uri=true"
    )


def _make_engine():
    url = settings.database_url
    if url.startswith("sqlite"):
        return create_engine(
            _shared_memory_sqlite_url(url),
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(url, pool_pre_ping=True)


def _async_database_url(url: str) -> str:
    """Rewrite a sync driver URL to its async counterpart.

    ``postgresql+psycopg://`` / ``postgresql://`` -> ``postgresql+asyncpg://``;
    ``sqlite://`` -> ``sqlite+aiosqlite://``. Any other scheme is returned
    unchanged (the async engine will raise for an unknown driver).
    """
    if url.startswith("postgresql+psycopg://"):
        return "postgresql+asyncpg://" + url[len("postgresql+psycopg://"):]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://"):]
    if url.startswith("sqlite://"):
        return "sqlite+aiosqlite://" + url[len("sqlite://"):]
    return url


def _make_async_engine():
    url = _shared_memory_sqlite_url(_async_database_url(settings.database_url))
    if url.startswith("sqlite"):
        return create_async_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_async_engine(url, pool_pre_ping=True)


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

async_engine = _make_async_engine()
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine, autoflush=False, autocommit=False, expire_on_commit=False
)


def new_async_engine():
    """Create a NEW async engine (its own connection pool).

    Same URL treatment as the shared ``async_engine`` (shared-cache
    SQLite, psycopg -> asyncpg). Used by the sync-compat shim
    (``app.services._sync_compat``): the shim runs on its own dedicated
    event-loop thread, so it needs its own engine/pool — sharing the
    process-wide ``async_engine`` across two loops makes asyncpg bind
    pooled connections to the loop that created them, and the next
    call on the other loop fails with a "different loop" error.
    """
    return _make_async_engine()


def init_db() -> None:
    """Schema is owned by Alembic — do not create tables on Postgres.

    SQLite-only convenience for local scripts/tests that are not
    migrated; production and CI Postgres must run ``alembic upgrade head``.
    """
    url = settings.database_url
    if url.startswith("sqlite"):
        Base.metadata.create_all(bind=engine)
        return
    import logging

    logging.getLogger(__name__).debug(
        "init_db skipped for non-SQLite URL (use Alembic migrations)"
    )


def get_db():
    """FastAPI dependency yielding a sync session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def get_async_db():
    """FastAPI dependency yielding an async session.

    Async counterpart of ``get_db`` (same name shape as the sync
    dependency, with the ``async_`` prefix so both can coexist while
    the API migrates in Phase 5b). The session is never committed
    here — services own the unit of work, as on the sync path.
    """
    db = AsyncSessionLocal()
    try:
        yield db
    finally:
        await db.close()
