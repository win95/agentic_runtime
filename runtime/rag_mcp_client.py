"""Async client for RAG MCP tools (hybrid / vector search)."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def _parse_tool_result(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"error": raw[:500]}
    return {"error": str(raw)[:500]}


async def ainvoke_rag_tool(tool_name: str, arguments: dict[str, Any]) -> dict:
    """Invoke one tool on the configured RAG MCP server."""
    url = (settings.rag_mcp_server_url or "").strip()
    if not url:
        raise RuntimeError("RAG_MCP_SERVER_URL is not configured")
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {"rag": {"url": url, "transport": settings.rag_mcp_transport}}
    )
    tools = await client.get_tools()
    tool = next((t for t in tools if t.name == tool_name), None)
    if tool is None:
        raise RuntimeError(f"RAG MCP tool {tool_name!r} not served at {url}")
    result = await tool.ainvoke(arguments)
    return _parse_tool_result(result)


async def arag_hybrid_search(
    query: str,
    *,
    collection_name: str | None = None,
    query_plan: bool = False,
    limit: int = 6,
) -> dict:
    args: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "query_plan": query_plan,
    }
    if collection_name:
        args["collection_name"] = collection_name
    return await ainvoke_rag_tool("rag_hybrid_search", args)


async def arag_vector_search(
    query: str,
    *,
    collection_name: str | None = None,
    limit: int = 10,
) -> dict:
    args: dict[str, Any] = {"query": query, "limit": limit}
    if collection_name:
        args["collection_name"] = collection_name
    return await ainvoke_rag_tool("rag_vector_search", args)