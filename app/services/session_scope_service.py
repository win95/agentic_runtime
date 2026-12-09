"""Session -> guest binding for the hotel data scope (Layer 1/L2)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.session import SessionGuestScope
from app.repositories.async_session_scope_repository import (
    AsyncSessionGuestScopeRepository,
)
from app.services._sync_compat import run_sync_service

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


async def get_session_guest_async(
    db: AsyncSession, session_id: str
) -> SessionGuestScope | None:
    """The guest bound to one session, or None when unbound."""
    if not session_id:
        return None
    return await AsyncSessionGuestScopeRepository(db).get_by_session(session_id)


def get_session_guest(db: Session, session_id: str) -> SessionGuestScope | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_session_guest_async, db, session_id)


async def bind_session_guest_async(
    db: AsyncSession,
    session_id: str,
    guest_id: str,
    guest_phone: str | None = None,
    mission_id: str | None = None,
) -> SessionGuestScope | None:
    """Bind a session to a guest (first sight wins — never rebind)."""
    if not session_id or not guest_id:
        return None
    existing = await get_session_guest_async(db, session_id)
    if existing is not None:
        return existing
    row = SessionGuestScope(
        session_id=session_id,
        guest_id=guest_id,
        guest_phone=guest_phone,
        mission_id=mission_id,
        created_at=_now(),
        updated_at=_now(),
    )
    AsyncSessionGuestScopeRepository(db).add(row)
    await db.commit()
    return row


def bind_session_guest(
    db: Session,
    session_id: str,
    guest_id: str,
    guest_phone: str | None = None,
    mission_id: str | None = None,
) -> SessionGuestScope | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        bind_session_guest_async, db,
        session_id,
        guest_id,
        guest_phone=guest_phone,
        mission_id=mission_id,
    )
