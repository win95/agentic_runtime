"""Service providers (Phase 5b, D1b)."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_async_db
from app.services import (
    agent_service,
    agent_version_service,
    execution_service,
    mission_service,
    permission_service,
    policy_service,
    router_service,
    sandbox_service,
    schedule_service,
    session_scope_service,
    session_service,
)


def _bind(module, db: AsyncSession, *names: str) -> SimpleNamespace:
    """Bind a service module's async implementations to one session."""
    return SimpleNamespace(
        **{name: partial(getattr(module, f"{name}_async"), db) for name in names}
    )


def get_mission_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        mission_service,
        db,
        "create_mission",
        "upsert_mission",
        "list_missions",
        "get_mission",
        "delete_mission",
    )


def get_agent_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        agent_service, db, "create_agent", "list_agents", "get_agent", "delete_agent"
    )


def get_agent_version_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        agent_version_service,
        db,
        "get_active_version",
        "get_version",
        "list_versions",
        "create_version",
        "ensure_version_for_agent",
        "activate_version",
    )


def get_execution_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        execution_service,
        db,
        "create_execution",
        "record_fast_answer_turn",
        "get_execution",
        "try_claim_execution",
        "reap_stale_running_executions",
        "list_executions",
        "cancel_execution",
        "get_execution_result",
        "resume_execution",
    )


def get_session_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        session_service,
        db,
        "list_session_executions",
        "get_session_summary",
        "check_session_ownership",
        "list_user_sessions",
        "check_session_binding",
        "load_session_history",
    )


def get_schedule_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        schedule_service,
        db,
        "create_schedule",
        "upsert_schedule",
        "list_schedules",
        "get_schedule",
        "update_schedule",
        "set_enabled",
        "delete_schedule",
        "run_due_schedules",
    )


def get_permission_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        permission_service,
        db,
        "find_usable_approval",
        "claim_approval",
        "find_pending",
        "create_request",
        "check_permission",
        "get_request",
        "list_pending",
        "approve_request",
        "deny_request",
    )


def get_policy_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        policy_service,
        db,
        "create_policy",
        "list_policies",
        "get_policy",
        "delete_policy",
    )


def get_sandbox_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        sandbox_service,
        db,
        "resolve_session_sandbox",
        "destroy_session_sandbox",
        "reap_idle_sandboxes",
    )


def get_session_scope_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(
        session_scope_service, db, "get_session_guest", "bind_session_guest"
    )


def get_router_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind(router_service, db, "enqueue_fallback")
