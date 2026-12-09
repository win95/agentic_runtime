"""Mission runtime admin — manual active-mode control (phase 5, F9).

Manual activate / deactivate for one runtime, plus the list of
runtimes currently in active mode. The service functions are the
source of truth (``app.services.mission_runtime_service``); this
router is only the HTTP skin over them, API-key authed like the
other admin routers (missions, schedules). Auto-deactivate (5-round
cap, setup exhaustion, session expiry) needs no endpoint — the beat
tick does it.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.exceptions import require_found
from app.core.security import require_api_key
from app.services import mission_runtime_service as service

router = APIRouter(
    prefix="/mission-runtimes",
    tags=["mission-runtimes"],
    dependencies=[Depends(require_api_key)],
)


class DeactivateBody(BaseModel):
    reason: str | None = None


@router.get("/active", response_model=list[dict[str, Any]])
async def list_active_runtimes() -> list[dict[str, Any]]:
    """Runtimes currently in active (beat-driven) mode."""
    return await service.list_active_runtimes_async()


@router.post("/{runtime_id}/activate", response_model=dict[str, Any])
async def activate_runtime(runtime_id: str) -> dict[str, Any]:
    """Switch a runtime into active mode (idempotent).

    404 when the runtime does not exist; 409 when it is expired
    (expired rows never resume — activate the latest generation
    instead).
    """
    runtime, outcome = await service.activate_runtime_async(runtime_id)
    require_found(runtime, "Mission runtime not found")
    if outcome == "expired":
        raise HTTPException(
            status_code=409,
            detail="Mission runtime is expired and cannot be re-activated",
        )
    return {"runtime": runtime, "outcome": outcome}


@router.post("/{runtime_id}/deactivate", response_model=dict[str, Any])
async def deactivate_runtime(runtime_id: str, body: DeactivateBody | None = None) -> dict[str, Any]:
    """Switch a runtime out of active mode (idempotent)."""
    runtime, outcome = await service.deactivate_runtime_async(
        runtime_id, (body.reason if body else None)
    )
    require_found(runtime, "Mission runtime not found")
    return {"runtime": runtime, "outcome": outcome}
