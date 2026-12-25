"""Database engine / session."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from infra.config import settings
from infra.models.base import Base

# In-memory SQLite database name shared by the sync and async engines
# (Phase 5b). Shared-cache databases are per-process: two processes
# (e.g. dev server + pytest) never see each other's rows, exactly as
# with the private ``:memory:`` databases this replaces.
_SHARED_MEMORY_SQLITE_NAME = "agentic_runtime_shared"


def _shared_memory_sqlite_url(url: str) -> str:
    """Rewrite an in-memory SQLite URL to the shared-cache URI."""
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
    timeout = settings.db_connect_timeout_seconds
    connect_args = {"connect_timeout": timeout} if timeout > 0 else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def _async_database_url(url: str) -> str:
    """Rewrite a sync driver URL to its async counterpart."""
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
    timeout = settings.db_connect_timeout_seconds
    connect_args = {"timeout": timeout} if timeout > 0 and "asyncpg" in url else {}
    return create_async_engine(url, pool_pre_ping=True, connect_args=connect_args)


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

async_engine = _make_async_engine()
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine, autoflush=False, autocommit=False, expire_on_commit=False
)


def new_async_engine():
    """Create a NEW async engine (its own connection pool)."""
    return _make_async_engine()


def init_db() -> None:
    """Schema is owned by Alembic — do not create tables on Postgres."""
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
    """FastAPI dependency yielding an async session."""
    db = AsyncSessionLocal()
    try:
        yield db
    finally:
        await db.close()
