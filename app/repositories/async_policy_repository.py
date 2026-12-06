"""Async policy repository — ``Policy`` rows.

Async mirror of ``app.repositories.policy_repository``: same methods
and semantics, ``select()`` API only. No commit here — services own it.
"""

from __future__ import annotations

from sqlalchemy import select

from app.models.catalog import Policy
from app.repositories.async_base import AsyncBaseRepository


class AsyncPolicyRepository(AsyncBaseRepository):
    """Data access for policies. No commit here — services own it."""

    async def get(self, policy_id: str) -> Policy | None:  # type: ignore[override]
        return await self.db.get(Policy, policy_id)

    async def list(self) -> list[Policy]:
        result = await self.db.execute(select(Policy).order_by(Policy.id))
        return list(result.scalars().all())

    def add(self, policy: Policy) -> Policy:  # type: ignore[override]
        self.db.add(policy)
        return policy

    async def delete(self, policy: Policy) -> None:  # type: ignore[override]
        await self.db.delete(policy)
