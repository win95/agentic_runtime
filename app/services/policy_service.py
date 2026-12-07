"""Policy service — CRUD over access-policy rows.

Extracted from ``app/routers/policies.py`` (Phase 3): the router did
full CRUD inline; the service now owns the unit of work (pre-check,
commit, IntegrityError mapping) and the router only maps domain
errors to HTTP.

Phase 5b (D1b): the implementations are async (``<name>_async``,
``AsyncSession`` + Phase 5a async repositories); every public function
keeps its sync name + signature as a sync-compat wrapper around the
async implementation (see ``app.services.mission_service`` for the
shim contract: the wrapper runs the async implementation on a fresh
``AsyncSession`` and cannot see uncommitted caller state).
"""

from __future__ import annotations

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.catalog import Policy
from app.repositories.async_policy_repository import AsyncPolicyRepository
from app.services._sync_compat import run_sync_service


class PolicyAlreadyExistsError(ValueError):
    """A policy with this id already exists. The API maps this to 409
    Conflict."""

    def __init__(self, policy_id: str):
        super().__init__(f"Policy {policy_id} already exists")
        self.policy_id = policy_id


async def create_policy_async(db: AsyncSession, data: dict) -> Policy:
    """Insert a policy. Raises PolicyAlreadyExistsError (409) when the
    id is taken — the pre-check gives the friendly error and the
    IntegrityError catch below is the safety net for a concurrent
    insert between the check and the commit."""
    if await AsyncPolicyRepository(db).get(data["id"]) is not None:
        raise PolicyAlreadyExistsError(data["id"])
    policy = Policy(**data)
    AsyncPolicyRepository(db).add(policy)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise PolicyAlreadyExistsError(data["id"]) from None
    await db.refresh(policy)
    return policy


def create_policy(db: Session, data: dict) -> Policy:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(create_policy_async, db, data)


async def list_policies_async(db: AsyncSession) -> list[Policy]:
    return await AsyncPolicyRepository(db).list()


def list_policies(db: Session) -> list[Policy]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_policies_async, db)


async def get_policy_async(db: AsyncSession, policy_id: str) -> Policy | None:
    return await AsyncPolicyRepository(db).get(policy_id)


def get_policy(db: Session, policy_id: str) -> Policy | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_policy_async, db, policy_id)


async def delete_policy_async(db: AsyncSession, policy_id: str) -> bool:
    """Delete a policy. Returns False when it does not exist."""
    policy = await AsyncPolicyRepository(db).get(policy_id)
    if policy is None:
        return False
    await AsyncPolicyRepository(db).delete(policy)
    await db.commit()
    return True


def delete_policy(db: Session, policy_id: str) -> bool:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(delete_policy_async, db, policy_id)
