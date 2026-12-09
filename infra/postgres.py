"""PostgreSQL access — reuses the app's SQLAlchemy session (Layer 6)."""

from __future__ import annotations

from sqlalchemy import text

from app.core.db import SessionLocal, engine, get_db

__all__ = ["SessionLocal", "engine", "get_db", "run_query"]


def run_query(sql: str, params: dict | None = None) -> list[dict]:
    """Run a read-only SQL query and return rows as dicts."""
    session = SessionLocal()
    try:
        result = session.execute(text(sql), params or {})
        return [dict(row) for row in result.mappings()]
    finally:
        session.close()
