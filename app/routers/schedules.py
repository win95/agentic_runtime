"""Schedule Manager — CRUD over recurring mission runs (cron)."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import not_found, raise_mapped, require_found
from app.core.security import require_api_key
from app.dependencies import get_schedule_service
from app.schemas.schedule import ScheduleCreate, ScheduleRead, ScheduleUpdate

router = APIRouter(
    prefix="/schedules", tags=["schedules"], dependencies=[Depends(require_api_key)]
)


@router.post("", response_model=ScheduleRead, status_code=201)
async def create_schedule(
    payload: ScheduleCreate, svc: SimpleNamespace = Depends(get_schedule_service)
):
    try:
        return await svc.create_schedule(payload.model_dump())
    except Exception as exc:
        raise_mapped(exc)


@router.get("", response_model=list[ScheduleRead])
async def list_schedules(svc: SimpleNamespace = Depends(get_schedule_service)):
    return await svc.list_schedules()


@router.get("/{schedule_id}", response_model=ScheduleRead)
async def get_schedule(
    schedule_id: str, svc: SimpleNamespace = Depends(get_schedule_service)
):
    return require_found(await svc.get_schedule(schedule_id), "Schedule not found")


@router.patch("/{schedule_id}", response_model=ScheduleRead)
async def update_schedule(
    schedule_id: str,
    payload: ScheduleUpdate,
    svc: SimpleNamespace = Depends(get_schedule_service),
):
    try:
        schedule = await svc.update_schedule(
            schedule_id, payload.model_dump(exclude_unset=True)
        )
    except Exception as exc:
        raise_mapped(exc)
    return require_found(schedule, "Schedule not found")


@router.post("/{schedule_id}/enable", response_model=ScheduleRead)
async def enable_schedule(
    schedule_id: str, svc: SimpleNamespace = Depends(get_schedule_service)
):
    return require_found(
        await svc.set_enabled(schedule_id, True), "Schedule not found"
    )


@router.post("/{schedule_id}/disable", response_model=ScheduleRead)
async def disable_schedule(
    schedule_id: str, svc: SimpleNamespace = Depends(get_schedule_service)
):
    return require_found(
        await svc.set_enabled(schedule_id, False), "Schedule not found"
    )


@router.delete("/{schedule_id}", status_code=204)
async def delete_schedule(
    schedule_id: str, svc: SimpleNamespace = Depends(get_schedule_service)
):
    if not await svc.delete_schedule(schedule_id):
        not_found("Schedule not found")
    return None
