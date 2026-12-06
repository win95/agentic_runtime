"""Dependency-injection providers for the async path (Phase 5a + 5b).

``get_async_db`` is the async-session provider (re-exported from
``app.core.db``); ``get_*_repository`` providers build one async
repository per ``AsyncSession``; ``get_*_service`` providers (Phase
5b) bind one async service's implementations to the request session.
Routers depend on these instead of constructing repositories (or
services) themselves.
"""

from __future__ import annotations

from app.core.db import get_async_db
from app.dependencies.repositories import (
    get_agent_repository,
    get_agent_version_repository,
    get_document_acl_repository,
    get_document_repository,
    get_execution_repository,
    get_execution_result_repository,
    get_mission_repository,
    get_permission_request_repository,
    get_policy_repository,
    get_schedule_repository,
    get_session_guest_scope_repository,
    get_session_repository,
    get_session_sandbox_repository,
    get_tool_repository,
)
from app.dependencies.services import (
    get_agent_service,
    get_agent_version_service,
    get_document_service,
    get_execution_service,
    get_mission_service,
    get_permission_service,
    get_policy_service,
    get_router_service,
    get_sandbox_service,
    get_schedule_service,
    get_session_scope_service,
    get_session_service,
)

__all__ = [
    "get_agent_repository",
    "get_agent_service",
    "get_agent_version_repository",
    "get_agent_version_service",
    "get_async_db",
    "get_document_acl_repository",
    "get_document_repository",
    "get_document_service",
    "get_execution_repository",
    "get_execution_result_repository",
    "get_execution_service",
    "get_mission_repository",
    "get_mission_service",
    "get_permission_request_repository",
    "get_permission_service",
    "get_policy_repository",
    "get_policy_service",
    "get_router_service",
    "get_sandbox_service",
    "get_schedule_repository",
    "get_schedule_service",
    "get_session_guest_scope_repository",
    "get_session_repository",
    "get_session_sandbox_repository",
    "get_session_scope_service",
    "get_session_service",
    "get_tool_repository",
]
