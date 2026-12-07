"""Mission Manager — CRUD over Mission config."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import not_found, raise_mapped, require_found
from app.core.security import require_api_key
from app.dependencies import get_mission_service
from app.schemas.mission import MissionCreate, MissionRead

router = APIRouter(
    prefix="/missions", tags=["missions"], dependencies=[Depends(require_api_key)]
)


@router.post("", response_model=MissionRead, status_code=201)
async def create_mission(
    payload: MissionCreate, svc: SimpleNamespace = Depends(get_mission_service)
):
    try:
        return await svc.create_mission(payload.model_dump())
    except Exception as exc:
        raise_mapped(exc)


@router.get("", response_model=list[MissionRead])
async def list_missions(svc: SimpleNamespace = Depends(get_mission_service)):
    return await svc.list_missions()


@router.get("/{mission_id}", response_model=MissionRead)
async def get_mission(
    mission_id: str, svc: SimpleNamespace = Depends(get_mission_service)
):
    return require_found(await svc.get_mission(mission_id), "Mission not found")


@router.delete("/{mission_id}", status_code=204)
async def delete_mission(
    mission_id: str, svc: SimpleNamespace = Depends(get_mission_service)
):
    try:
        deleted = await svc.delete_mission(mission_id)
    except Exception as exc:
        raise_mapped(exc)
    if not deleted:
        not_found("Mission not found")
    return None
