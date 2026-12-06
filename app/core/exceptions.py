"""Central domain-exception → HTTP mapping.

Services raise domain exceptions (never HTTP); routers used to repeat
the same try/except translation in every file. The mapping lives here
now — one place, byte-identical status codes and detail messages to
what the routers raised before.

Notes on the mappings:
- ``InvalidCronError`` / ``ScheduleMissionNotFoundError`` map to 400,
  not 422 — that is what the schedules router always raised, and the
  contract is unchanged.
- The deliberate 404-instead-of-403 ownership rule is untouched: it
  lives in ``app/core/security.py`` (``require_own_execution`` /
  ``require_mission_for_role``), not here.
- ``require_found`` covers the other half of the not-found story: the
  ``obj is None → 404`` checks services return None for.
- Only mappings identical across routers today are centralized. The
  documents router's ``ValueError → 400`` stays local (it is a
  single-file mapping, not a shared one), and the lark / fast-router
  helpers that raise ``HTTPException`` directly moved verbatim into
  their services (see those modules) instead of being remapped here.
- Phase 6: the lark / fast-router helpers no longer raise
  ``HTTPException`` — they raise the domain exceptions below
  (``UserServiceError`` family, ``DispatchFailedError``,
  ``FallbackInvalidInputError``) and the routers map them here via
  ``raise_mapped``. Status codes and detail strings are byte-identical
  to the ``HTTPException``s they replace (verified by the mapping
  probes in phase6.md).
"""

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
    """The user service (an HTTP dependency of the lark sync) failed.

    Carries the exact HTTP status + detail the endpoint used to raise
    directly, so the mapping below is byte-identical. Subclasses fix
    the status/detail per failure mode; the base class itself is never
    raised. ``update_profile`` catches this base class (it never
    raises — any user-service failure means "profile not stored").
    """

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
    """A user-service call returned a non-success status → 502.

    ``operation`` is ``lookup`` / ``create`` / ``link``; the detail
    names the upstream status, exactly as the old raise did.
    """

    def __init__(self, operation: str, upstream_status: int):
        super().__init__(
            502, f"user service {operation} failed ({upstream_status})"
        )
        self.operation = operation
        self.upstream_status = upstream_status


class DispatchFailedError(Exception):
    """A dispatch/enqueue failed (broker down etc.) → 502.

    Raised by ``router_service.enqueue_fallback`` (and, via the same
    detail string, by the execution create path) when the broker call
    raises. ``detail`` is the full ``"dispatch failed: <exc>"`` string.
    """

    def __init__(self, exc: Exception):
        detail = f"dispatch failed: {exc}"
        super().__init__(detail)
        self.detail = detail


class FallbackInvalidInputError(Exception):
    """The fallback enqueue input failed validation → 422.

    ``problems`` is the ``create_execution`` problems list; the mapped
    detail formats it exactly as the old raise did.
    """

    def __init__(self, problems: list[str]):
        super().__init__(f"Invalid execution input: {problems}")
        self.problems = problems


def domain_exception_to_http(exc: Exception) -> HTTPException | None:
    """Map a known domain exception to its HTTP error.

    Returns None for unknown exceptions — the caller re-raises those
    unchanged. Status codes and detail messages are byte-identical to
    what the routers raised before this mapping existed.
    """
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
    """Raise the mapped HTTP error for a domain exception, or re-raise
    the original exception unchanged when it has no mapping."""
    mapped = domain_exception_to_http(exc)
    if mapped is not None:
        raise mapped from exc
    raise exc


def require_found(obj: T | None, detail: str) -> T:
    """Return ``obj`` or raise 404 — the get-or-404 shared by routers
    for service calls that return None when the row does not exist."""
    if obj is None:
        raise HTTPException(status_code=404, detail=detail)
    return obj


def not_found(detail: str) -> NoReturn:
    """Raise 404 — for service calls that return False when the row
    does not exist (deletes)."""
    raise HTTPException(status_code=404, detail=detail)


def execution_problems_http(problems: list[str]) -> HTTPException:
    """HTTP error for a failed ``create_execution`` call: the mission
    sentinel maps to 404, any other validation problem to 422.

    Shared by the executions and threads routers (identical messages);
    the guest router keeps its own variant — its mission-not-found
    detail names the mission id.
    """
    if problems == ["__mission_not_found__"]:
        return HTTPException(status_code=404, detail="Mission not found")
    return HTTPException(
        status_code=422, detail=f"Invalid execution input: {problems}"
    )
