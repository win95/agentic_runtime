"""Database engine / sessions for the RAG service."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool

from services.rag_mcp_server.config import settings


class Base(DeclarativeBase):
    pass


def _make_sync_engine():
    url = settings.rag_service_database_url
    if url.startswith("sqlite"):
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(url, pool_pre_ping=True)


def _make_async_engine():
    url = settings.resolved_async_database_url
    if url.startswith("sqlite"):
        return create_async_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_async_engine(url, pool_pre_ping=True)


engine = _make_sync_engine()
async_engine = _make_async_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine, autoflush=False, autocommit=False, expire_on_commit=False
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def get_async_db():
    async with AsyncSessionLocal() as session:
        yield session


def new_async_engine():
    """Dedicated async engine (sync-compat shim uses its own pool)."""
    return _make_async_engine()


def import_models_for_metadata() -> None:
    """Register ORM models on ``Base.metadata`` (Alembic + create_all)."""
    from services.rag_mcp_server.rag.app import models as app_models  # noqa: F401
    from services.rag_mcp_server.rag.ontology import models as ontology_models  # noqa: F401

    _ = (app_models, ontology_models)