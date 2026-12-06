"""Permission-request repository — ``PermissionRequest`` rows."""

from __future__ import annotations

from datetime import datetime

from app.models.execution import PermissionRequest
from app.repositories.base import BaseRepository


class PermissionRequestRepository(BaseRepository):
    """Data access for human-approval requests. No commit here.

    ``expire_stale`` and ``claim_approval`` keep their bulk
    ``Query.update(..., synchronize_session=False)`` semantics: the
    service commits after the call and checks the rows-affected
    count for the atomic claim.
    """

    def get(self, request_id: str) -> PermissionRequest | None:  # type: ignore[override]
        return self.db.get(PermissionRequest, request_id)

    def add(self, row: PermissionRequest) -> PermissionRequest:  # type: ignore[override]
        self.db.add(row)
        return row

    def expire_stale(self, tool_name: str, target: str, now: datetime) -> int:
        """Mark past-expiry pending/approved rows for one action expired."""
        return (
            self.db.query(PermissionRequest)
            .filter(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status.in_(["pending", "approved"]),
                PermissionRequest.expires_at <= now,
            )
            .update({"status": "expired"}, synchronize_session=False)
        )

    def find_usable_approval(
        self, tool_name: str, target: str, now: datetime
    ) -> PermissionRequest | None:
        """An approved, unexpired, unused record for one (tool, target)."""
        return (
            self.db.query(PermissionRequest)
            .filter(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status == "approved",
                PermissionRequest.expires_at > now,
            )
            .order_by(PermissionRequest.decided_at.desc())
            .first()
        )

    def claim_approval(self, request_id: str, now: datetime) -> int:
        """Atomically consume one approval. Returns rows affected."""
        return (
            self.db.query(PermissionRequest)
            .filter(
                PermissionRequest.id == request_id,
                PermissionRequest.status == "approved",
                PermissionRequest.expires_at > now,
            )
            .update(
                {"status": "used", "decided_at": now},
                synchronize_session=False,
            )
        )

    def find_pending(
        self, tool_name: str, target: str, now: datetime
    ) -> PermissionRequest | None:
        """An unexpired pending record for one (tool, target), if any."""
        return (
            self.db.query(PermissionRequest)
            .filter(
                PermissionRequest.tool_name == tool_name,
                PermissionRequest.target == target,
                PermissionRequest.status == "pending",
                PermissionRequest.expires_at > now,
            )
            .order_by(PermissionRequest.created_at.asc())
            .first()
        )

    def list_pending(self, limit: int = 50) -> list[PermissionRequest]:
        """Pending requests, oldest first (the ones needing a human)."""
        return (
            self.db.query(PermissionRequest)
            .filter(PermissionRequest.status == "pending")
            .order_by(PermissionRequest.created_at.asc())
            .limit(limit)
            .all()
        )
