"""Async permission-request repository — ``PermissionRequest`` rows.

Async mirror of ``app.repositories.permission_repository``: same
methods and semantics, ``select()`` / Core ``update()`` API only.
No commit here — services own it.

``expire_stale`` and ``claim_approval`` keep their bulk-update
semantics: the service commits after the call and checks the
rows-affected count for the atomic claim. The Core ``update()``
used here does not synchronize in-session objects (same caveat as
the sync ``Query.update(..., synchronize_session=False)``).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select, update

from app.models.execution import PermissionRequest
from app.repositories.async_base import AsyncBaseRepository


class AsyncPermissionRequestRepository(AsyncBaseRepository):
    """Data access for human-approval requests. No commit here."""

    async def get(self, request_id: str) -> PermissionRequest | None:  # type: ignore[override]
        return await self.db.get(PermissionRequest, request_id)

    def add(self, row: PermissionRequest) -> PermissionRequest:  # type: ignore[override]
        self.db.add(row)
        return row

    async def expire_stale(self, tool_name: str, target: str, now: datetime) -> int:
        """Mark past-expiry pending/approved rows for one action expired."""
        result = await self.db.execute(
            update(PermissionRequest)
            .where(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status.in_(["pending", "approved"]),
                PermissionRequest.expires_at <= now,
            )
            .values(status="expired")
        )
        return result.rowcount

    async def find_usable_approval(
        self, tool_name: str, target: str, now: datetime
    ) -> PermissionRequest | None:
        """An approved, unexpired, unused record for one (tool, target)."""
        result = await self.db.execute(
            select(PermissionRequest)
            .where(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status == "approved",
                PermissionRequest.expires_at > now,
            )
            .order_by(PermissionRequest.decided_at.desc())
            .limit(1)
        )
        return result.scalars().first()

    async def claim_approval(self, request_id: str, now: datetime) -> int:
        """Atomically consume one approval. Returns rows affected."""
        result = await self.db.execute(
            update(PermissionRequest)
            .where(
                PermissionRequest.id == request_id,
                PermissionRequest.status == "approved",
                PermissionRequest.expires_at > now,
            )
            .values(status="used", decided_at=now)
        )
        return result.rowcount

    async def find_pending(
        self, tool_name: str, target: str, now: datetime
    ) -> PermissionRequest | None:
        """An unexpired pending record for one (tool, target), if any."""
        result = await self.db.execute(
            select(PermissionRequest)
            .where(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status == "pending",
                PermissionRequest.expires_at > now,
            )
            .order_by(PermissionRequest.created_at.asc())
            .limit(1)
        )
        return result.scalars().first()

    async def list_pending(self, limit: int = 50) -> list[PermissionRequest]:
        """Pending requests, oldest first (the ones needing a human)."""
        result = await self.db.execute(
            select(PermissionRequest)
            .where(PermissionRequest.status == "pending")
            .order_by(PermissionRequest.created_at.asc())
            .limit(limit)
        )
        return list(result.scalars().all())
