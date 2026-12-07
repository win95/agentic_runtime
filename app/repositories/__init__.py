"""Repositories — sync-first data access for ``app/services/``.

One repository class per aggregate, each taking a sync ``Session`` in
``__init__``. Repositories only read/write through the session; they
never commit — services own the unit of work and commit at exactly
the points they did before this layer existed.
"""

from __future__ import annotations

from app.repositories.agent_repository import AgentRepository, AgentVersionRepository
from app.repositories.base import BaseRepository
from app.repositories.document_repository import (
    DocumentACLRepository,
    DocumentRepository,
)
from app.repositories.execution_repository import (
    ExecutionRepository,
    ExecutionResultRepository,
)
from app.repositories.mission_repository import MissionRepository
from app.repositories.permission_repository import PermissionRequestRepository
from app.repositories.policy_repository import PolicyRepository
from app.repositories.sandbox_repository import SessionSandboxRepository
from app.repositories.schedule_repository import ScheduleRepository
from app.repositories.session_repository import SessionRepository
from app.repositories.session_scope_repository import SessionGuestScopeRepository
from app.repositories.tool_repository import ToolRepository

__all__ = [
    "AgentRepository",
    "AgentVersionRepository",
    "BaseRepository",
    "DocumentACLRepository",
    "DocumentRepository",
    "ExecutionRepository",
    "ExecutionResultRepository",
    "MissionRepository",
    "PermissionRequestRepository",
    "PolicyRepository",
    "ScheduleRepository",
    "SessionGuestScopeRepository",
    "SessionRepository",
    "SessionSandboxRepository",
    "ToolRepository",
]
