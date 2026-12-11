"""Tool Registry API — list the tools the runtime can call."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.security import require_api_key
from app.dependencies import get_tool_repository
from app.repositories.async_tool_repository import AsyncToolRepository
from app.schemas.agent import ToolRead
from runtime.tools.registry import registry

router = APIRouter(
    prefix="/tools", tags=["tools"], dependencies=[Depends(require_api_key)]
)


@router.get("", response_model=list[ToolRead])
async def list_tools():
    """Tools registered in the runtime registry (the callable set)."""
    return [
        ToolRead(
            id=entry.name,
            name=entry.name,
            description=entry.description,
            capability=entry.capability,
            input_schema=entry.input_schema,
            output_schema={},
            permission=entry.permission,
            implementation=entry.implementation,
            timeout_seconds=entry.timeout_seconds,
            retry_count=entry.retry_count,
            read_only=entry.read_only,
            is_active=True,
        )
        for entry in registry.list()
    ]


@router.get("/db", response_model=list[ToolRead])
async def list_db_tools(
    tool_repo: AsyncToolRepository = Depends(get_tool_repository),
):
    """Tool metadata rows stored in PostgreSQL (if any were registered)."""
    return await tool_repo.list()
