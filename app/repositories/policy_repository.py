"""Policy repository — ``Policy`` rows."""

from __future__ import annotations

from app.repositories.base import BaseRepository
from infra.models.catalog import Policy


class PolicyRepository(BaseRepository):
    """Data access for policies. No commit here — services own it."""

    def get(self, policy_id: str) -> Policy | None:  # type: ignore[override]
        return self.db.get(Policy, policy_id)

    def list(self) -> list[Policy]:
        return self.db.query(Policy).order_by(Policy.id).all()

    def add(self, policy: Policy) -> Policy:  # type: ignore[override]
        self.db.add(policy)
        return policy

    def delete(self, policy: Policy) -> None:  # type: ignore[override]
        self.db.delete(policy)
