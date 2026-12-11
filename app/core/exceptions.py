"""Central domain-exception → HTTP mapping."""

from __future__ import annotations

from typing import NoReturn, TypeVar

from fastapi import HTTPException

from app.services.agent_service import (
    AgentAlreadyExistsError,
    AgentHasVersionsError,
)
from app.services.agent_version_service import AgentVersionNotFoundError
from app.services.execution_service import ExecutionNotResumableError
from app.services.mission_service import (
    MissionAlreadyExistsError,
    MissionHasExecutionsError,
    MissionHasSchedulesError,
)
from app.services.policy_service import PolicyAlreadyExistsError
from app.services.schedule_service import (
    InvalidCronError,
    ScheduleMissionNotFoundError,
)

T = TypeVar("T")


class UserServiceError(Exception):
    """The user service (an HTTP dependency of the lark sync) failed."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class UserServiceNotConfiguredError(UserServiceError):
    """``USER_SERVICE_API_KEY`` is not configured → 503."""

    def __init__(self):
        super().__init__(503, "USER_SERVICE_API_KEY is not configured")


class UserServiceUnreachableError(UserServiceError):
    """The user service could not be reached (``httpx.RequestError``) → 502."""

    def __init__(self, exc: Exception):
        super().__init__(502, f"user service unreachable: {exc}")


class UserAccountDisabledError(UserServiceError):
    """The user service refuses a disabled account (P1-5) → 403."""

    def __init__(self):
        super().__init__(403, "user account is disabled")


class UserServiceOperationError(UserServiceError):
    """A user-service call returned a non-success status → 502."""

    def __init__(self, operation: str, upstream_status: int):
        super().__init__(
            502, f"user service {operation} failed ({upstream_status})"
        )
        self.operation = operation
        self.upstream_status = upstream_status


class DispatchFailedError(Exception):
    """A dispatch/enqueue failed (broker down etc.) → 502."""

    def __init__(self, exc: Exception):
        detail = f"dispatch failed: {exc}"
        super().__init__(detail)
        self.detail = detail


class FallbackInvalidInputError(Exception):
    """The fallback enqueue input failed validation → 422."""

    def __init__(self, problems: list[str]):
        super().__init__(f"Invalid execution input: {problems}")
        self.problems = problems


def domain_exception_to_http(exc: Exception) -> HTTPException | None:
    """Map a known domain exception to its HTTP error."""
    if isinstance(exc, MissionAlreadyExistsError):
        return HTTPException(
            status_code=409, detail=f"Mission {exc.mission_id} already exists"
        )
    if isinstance(exc, MissionHasExecutionsError):
        return HTTPException(
            status_code=409,
            detail=(
                f"Mission has {exc.execution_count} execution(s) "
                "and cannot be deleted"
            ),
        )
    if isinstance(exc, MissionHasSchedulesError):
        return HTTPException(
            status_code=409,
            detail=(
                f"Mission has {exc.schedule_count} schedule(s) "
                "and cannot be deleted"
            ),
        )
    if isinstance(exc, InvalidCronError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, ScheduleMissionNotFoundError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, AgentVersionNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, AgentAlreadyExistsError):
        return HTTPException(
            status_code=409, detail=f"Agent {exc.agent_id} already exists"
        )
    if isinstance(exc, AgentHasVersionsError):
        return HTTPException(
            status_code=409,
            detail=(
                f"Agent has {exc.version_count} version(s) "
                "and cannot be deleted"
            ),
        )
    if isinstance(exc, PolicyAlreadyExistsError):
        return HTTPException(
            status_code=409, detail=f"Policy {exc.policy_id} already exists"
        )
    if isinstance(exc, ExecutionNotResumableError):
        return HTTPException(
            status_code=409,
            detail=f"Execution is {exc.status}, not INTERRUPTED",
        )
    if isinstance(exc, UserServiceError):
        return HTTPException(status_code=exc.status_code, detail=exc.detail)
    if isinstance(exc, DispatchFailedError):
        return HTTPException(status_code=502, detail=exc.detail)
    if isinstance(exc, FallbackInvalidInputError):
        return HTTPException(
            status_code=422, detail=f"Invalid execution input: {exc.problems}"
        )
    return None


def raise_mapped(exc: Exception) -> NoReturn:
    """Raise the mapped HTTP error for a domain exception, or re-raise"""
    mapped = domain_exception_to_http(exc)
    if mapped is not None:
        raise mapped from exc
    raise exc


def require_found(obj: T | None, detail: str) -> T:
    """Return ``obj`` or raise 404 — the get-or-404 shared by routers"""
    if obj is None:
        raise HTTPException(status_code=404, detail=detail)
    return obj


def not_found(detail: str) -> NoReturn:
    """Raise 404 — for service calls that return False when the row"""
    raise HTTPException(status_code=404, detail=detail)


def execution_problems_http(problems: list[str]) -> HTTPException:
    """HTTP error for a failed ``create_execution`` call: the mission"""
    if problems == ["__mission_not_found__"]:
        return HTTPException(status_code=404, detail="Mission not found")
    return HTTPException(
        status_code=422, detail=f"Invalid execution input: {problems}"
    )
