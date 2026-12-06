"""Async repository providers (Phase 5a DI layer).

One provider per async repository class. Each takes the request-scoped
``AsyncSession`` from ``get_async_db`` and returns a repository bound
to it. Providers are plain functions (not async) — constructing a
repository does no I/O. No service providers here: see
``app/dependencies/__init__.py`` for why they are deferred to Phase 5b.
"""

from __future__ import annotations

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.repositories.async_agent_repository import (
    AsyncAgentRepository,
    AsyncAgentVersionRepository,
)
from app.repositories.async_document_repository import (
    AsyncDocumentACLRepository,
    AsyncDocumentRepository,
)
from app.repositories.async_execution_repository import (
    AsyncExecutionRepository,
    AsyncExecutionResultRepository,
)
from app.repositories.async_mission_repository import AsyncMissionRepository
from app.repositories.async_permission_repository import (
    AsyncPermissionRequestRepository,
)
from app.repositories.async_policy_repository import AsyncPolicyRepository
from app.repositories.async_sandbox_repository import AsyncSessionSandboxRepository
from app.repositories.async_schedule_repository import AsyncScheduleRepository
from app.repositories.async_session_repository import AsyncSessionRepository
from app.repositories.async_session_scope_repository import (
    AsyncSessionGuestScopeRepository,
)
from app.repositories.async_tool_repository import AsyncToolRepository


def get_mission_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncMissionRepository:
    return AsyncMissionRepository(db)


def get_agent_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncAgentRepository:
    return AsyncAgentRepository(db)


def get_agent_version_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncAgentVersionRepository:
    return AsyncAgentVersionRepository(db)


def get_execution_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncExecutionRepository:
    return AsyncExecutionRepository(db)


def get_execution_result_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncExecutionResultRepository:
    return AsyncExecutionResultRepository(db)


def get_session_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncSessionRepository:
    return AsyncSessionRepository(db)


def get_schedule_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncScheduleRepository:
    return AsyncScheduleRepository(db)


def get_permission_request_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncPermissionRequestRepository:
    return AsyncPermissionRequestRepository(db)


def get_document_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncDocumentRepository:
    return AsyncDocumentRepository(db)


def get_document_acl_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncDocumentACLRepository:
    return AsyncDocumentACLRepository(db)


def get_session_sandbox_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncSessionSandboxRepository:
    return AsyncSessionSandboxRepository(db)


def get_session_guest_scope_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncSessionGuestScopeRepository:
    return AsyncSessionGuestScopeRepository(db)


def get_policy_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncPolicyRepository:
    return AsyncPolicyRepository(db)


def get_tool_repository(
    db: AsyncSession = Depends(get_async_db),
) -> AsyncToolRepository:
    return AsyncToolRepository(db)
