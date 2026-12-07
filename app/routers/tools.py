"""Tool Registry API — list the tools the runtime can call.

The registry is the source of the callable tools (see runtime/tools);
the DB rows hold the registered metadata. Runtime permission is enforced
per execution context (mission/tenant), not by this listing.

D5 documented exception: this module imports
``runtime.tools.registry`` (the callable tool set) — the app ->
runtime import is allowed (the tool registry lives in ``runtime/``).
No NEW cross-boundary imports were added in Phase 5b.
"""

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
