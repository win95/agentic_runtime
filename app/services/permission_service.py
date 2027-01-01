"""Human approval for destructive tool calls — Option C (docs/hooks.md)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.repositories.async_permission_repository import (
    AsyncPermissionRequestRepository,
)
from app.services._sync_compat import run_sync_service
from infra.models.execution import PermissionRequest

logger = logging.getLogger(__name__)

PENDING_TTL = timedelta(hours=24)
APPROVED_TTL = timedelta(minutes=60)


def new_request_id() -> str:
    return f"perm_{uuid.uuid4().hex[:12]}"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


async def _expire_stale_async(
    db: AsyncSession, tool_name: str, target: str
) -> None:
    """Mark past-expiry pending/approved rows for one (tool, target) expired."""
    await AsyncPermissionRequestRepository(db).expire_stale(tool_name, target, _now())
    await db.commit()


def _expire_stale(db: Session, tool_name: str, target: str) -> None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(_expire_stale_async, db, tool_name, target)


async def find_usable_approval_async(
    db: AsyncSession, tool_name: str, target: str
) -> PermissionRequest | None:
    """An approved, unexpired, unused record for one (tool, target)."""
    return await AsyncPermissionRequestRepository(db).find_usable_approval(
        tool_name, target, _now()
    )


def find_usable_approval(
    db: Session, tool_name: str, target: str
) -> PermissionRequest | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(find_usable_approval_async, db, tool_name, target)


async def claim_approval_async(
    db: AsyncSession, request: PermissionRequest
) -> bool:
    """Atomically consume one approval. True iff this caller claimed it."""
    rows = await AsyncPermissionRequestRepository(db).claim_approval(
        request.id, _now()
    )
    await db.commit()
    return rows == 1


def claim_approval(db: Session, request: PermissionRequest) -> bool:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    _ = request.id
    return run_sync_service(claim_approval_async, db, request)


async def find_pending_async(
    db: AsyncSession, tool_name: str, target: str
) -> PermissionRequest | None:
    """An unexpired pending record for one (tool, target), if any."""
    return await AsyncPermissionRequestRepository(db).find_pending(
        tool_name, target, _now()
    )


def find_pending(
    db: Session, tool_name: str, target: str
) -> PermissionRequest | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(find_pending_async, db, tool_name, target)


def _notify_created(row: PermissionRequest) -> None:
    """Best-effort Slack ping for a new pending request. Never raises."""
    try:
        from infra.config import settings
        from runtime.notifications import slack as slack_notify

        slack_notify.notify_permission_request(
            request_id=row.id,
            tool_name=row.tool_name,
            target=row.target,
            execution_id=row.execution_id,
            mission_id=row.mission_id,
            enabled=settings.slack_notifications_enabled,
            webhook_url=settings.slack_webhook_url,
        )
    except Exception as exc:  # noqa: BLE001 — notification never fails a run
        logger.warning("Permission-request Slack ping failed: %s", exc)


async def create_request_async(
    db: AsyncSession,
    *,
    execution_id: str | None,
    mission_id: str | None,
    agent_id: str | None,
    tool_name: str,
    target: str,
    tool_input: dict,
) -> PermissionRequest:
    """Create a pending request (24h expiry) and ping Slack about it."""
    row = PermissionRequest(
        id=new_request_id(),
        execution_id=execution_id,
        mission_id=mission_id,
        agent_id=agent_id,
        tool_name=tool_name,
        target=target,
        tool_input=dict(tool_input or {}),
        status="pending",
        expires_at=_now() + PENDING_TTL,
    )
    AsyncPermissionRequestRepository(db).add(row)
    await db.commit()
    await db.refresh(row)
    _notify_created(row)
    return row


def create_request(
    db: Session,
    *,
    execution_id: str | None,
    mission_id: str | None,
    agent_id: str | None,
    tool_name: str,
    target: str,
    tool_input: dict,
) -> PermissionRequest:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        create_request_async, db,
        execution_id=execution_id,
        mission_id=mission_id,
        agent_id=agent_id,
        tool_name=tool_name,
        target=target,
        tool_input=tool_input,
    )


async def check_permission_async(
    db: AsyncSession,
    *,
    execution_id: str | None,
    mission_id: str | None,
    agent_id: str | None,
    tool_name: str,
    target: str,
    tool_input: dict,
) -> tuple[str, PermissionRequest | None]:
    """Decide one destructive call: ("allowed" | "pending" | "requested", row)."""
    await _expire_stale_async(db, tool_name, target)
    approval = await find_usable_approval_async(db, tool_name, target)
    if approval is not None and await claim_approval_async(db, approval):
        return "allowed", approval
    pending = await find_pending_async(db, tool_name, target)
    if pending is not None:
        return "pending", pending
    return "requested", await create_request_async(
        db,
        execution_id=execution_id,
        mission_id=mission_id,
        agent_id=agent_id,
        tool_name=tool_name,
        target=target,
        tool_input=tool_input,
    )


def check_permission(
    db: Session,
    *,
    execution_id: str | None,
    mission_id: str | None,
    agent_id: str | None,
    tool_name: str,
    target: str,
    tool_input: dict,
) -> tuple[str, PermissionRequest | None]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        check_permission_async, db,
        execution_id=execution_id,
        mission_id=mission_id,
        agent_id=agent_id,
        tool_name=tool_name,
        target=target,
        tool_input=tool_input,
    )


async def get_request_async(
    db: AsyncSession, request_id: str
) -> PermissionRequest | None:
    return await AsyncPermissionRequestRepository(db).get(request_id)


def get_request(db: Session, request_id: str) -> PermissionRequest | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_request_async, db, request_id)


async def list_pending_async(
    db: AsyncSession, limit: int = 50
) -> list[PermissionRequest]:
    """Pending requests, oldest first (the ones needing a human)."""
    return await AsyncPermissionRequestRepository(db).list_pending(limit)


def list_pending(db: Session, limit: int = 50) -> list[PermissionRequest]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_pending_async, db, limit)


async def approve_request_async(
    db: AsyncSession, request_id: str, note: str | None = None
) -> PermissionRequest | None:
    """Approve a pending request (60-minute single-use window)."""
    row = await get_request_async(db, request_id)
    if row is None or row.status != "pending":
        return None
    row.status = "approved"
    row.decided_at = _now()
    row.expires_at = _now() + APPROVED_TTL
    row.decision_note = note
    await db.commit()
    await db.refresh(row)
    return row


def approve_request(
    db: Session, request_id: str, note: str | None = None
) -> PermissionRequest | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(approve_request_async, db, request_id, note)


async def deny_request_async(
    db: AsyncSession, request_id: str, note: str | None = None
) -> PermissionRequest | None:
    """Deny a pending request. Returns None when missing or not pending."""
    row = await get_request_async(db, request_id)
    if row is None or row.status != "pending":
        return None
    row.status = "denied"
    row.decided_at = _now()
    row.decision_note = note
    await db.commit()
    await db.refresh(row)
    return row


def deny_request(
    db: Session, request_id: str, note: str | None = None
) -> PermissionRequest | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(deny_request_async, db, request_id, note)
