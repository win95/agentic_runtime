"""Result Manager — retrieve the result of a finished execution.

D5 documented exception: this module imports ``runtime.guest_result``
(guest-result projection) — the app -> runtime import is allowed
(guest projection lives in ``runtime/``). No NEW cross-boundary
imports were added in Phase 5b.
"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import require_found
from app.core.security import (
    get_current_user,
    require_api_key_or_user,
    require_own_execution,
)
from app.dependencies import get_execution_service
from app.schemas.execution import ExecutionResultRead
from runtime.guest_result import is_guest_api_execution, project_guest_result

router = APIRouter(
    prefix="/executions",
    tags=["results"],
    dependencies=[Depends(require_api_key_or_user)],
)


@router.get("/{execution_id}/result", response_model=ExecutionResultRead)
async def get_result(
    execution_id: str,
    svc: SimpleNamespace = Depends(get_execution_service),
    user: dict | None = Depends(get_current_user),
):
    execution = require_found(
        await svc.get_execution(execution_id), "Execution not found"
    )
    require_own_execution(execution, user)
    result = require_found(
        await svc.get_execution_result(execution_id),
        "Result not ready yet",
    )
    output = dict(result.output or {})
    evidence = list(result.evidence or [])
    if is_guest_api_execution(execution.input):
        output, evidence = project_guest_result(
            output,
            evidence,
            session_id=execution.session_id,
            execution_input=execution.input,
        )
    return ExecutionResultRead(
        execution_id=result.execution_id,
        output=output,
        evidence=evidence,
        created_at=result.created_at,
    )
