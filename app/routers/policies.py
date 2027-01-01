"""Policy Manager — CRUD over access policies (tenant -> capabilities/tools)."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter, Depends

from app.core.exceptions import not_found, raise_mapped, require_found
from app.core.security import require_api_key
from app.dependencies import get_policy_service
from app.schemas.misc import PolicyCreate, PolicyRead

router = APIRouter(
    prefix="/policies", tags=["policies"], dependencies=[Depends(require_api_key)]
)


@router.post("", response_model=PolicyRead, status_code=201)
async def create_policy(
    payload: PolicyCreate, svc: SimpleNamespace = Depends(get_policy_service)
):
    try:
        return await svc.create_policy(payload.model_dump())
    except Exception as exc:
        raise_mapped(exc)


@router.get("", response_model=list[PolicyRead])
async def list_policies(svc: SimpleNamespace = Depends(get_policy_service)):
    return await svc.list_policies()


@router.get("/{policy_id}", response_model=PolicyRead)
async def get_policy(
    policy_id: str, svc: SimpleNamespace = Depends(get_policy_service)
):
    return require_found(await svc.get_policy(policy_id), "Policy not found")


@router.delete("/{policy_id}", status_code=204)
async def delete_policy(
    policy_id: str, svc: SimpleNamespace = Depends(get_policy_service)
):
    if not await svc.delete_policy(policy_id):
        not_found("Policy not found")
    return None
