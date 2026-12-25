"""The run's tool list: MCP load + registry permission filter."""

from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)


def tools_prompt_text(tools: list) -> str:
    """Text a model would be shown for these tools (name, description, args)."""
    return "".join(
        getattr(t, "name", "")
        + (getattr(t, "description", "") or "")
        + json.dumps(getattr(t, "args", {}) or {}, default=str)
        for t in tools
    )


def _warn_missing_rag_tools(registry, mission_id: str) -> None:
    """Warn when the worker's document search did not come from the rag server.

    The run continues, but the worker then has no document search: the
    rag MCP server is the only source of search_worker_documents.
    """
    rag_entry = registry.get("search_worker_documents")
    if rag_entry is not None and rag_entry.origin == "mcp:rag":
        return
    fallback = (
        f"search_worker_documents is registered from {rag_entry.origin}, not the rag server"
        if rag_entry is not None
        else "the worker has no search_worker_documents tool at all"
    )
    logger.warning(
        "RAG MCP tools not loaded for mission %s (worker "
        "subagent / retrieval needs search_worker_documents "
        "from the rag server): check RAG_MCP_SERVER_URL and "
        "RAG_MCP_TOOL_CAPABILITIES (worker_rag) — %s",
        mission_id or "?",
        fallback,
    )


async def load_run_tools_async(state: dict, mission: dict, context: dict) -> list:
    """Every tool this run may use, built-in and MCP, permission-filtered.

    MCP tools go through the same registry check as built-in tools:
    load_mcp_tools registers only the MCP tools mapped to a capability
    (default deny), and get_langchain_tools filters everything by the
    run context. The MCP servers are contacted only when the mission
    needs one of their capabilities. The rag server is loaded for the
    worker even though the mission itself never names worker_rag (see
    effective_mcp_capabilities); the union is load-only, so the
    registry still hides the rag tools from agents not granted them.
    """
    from runtime.tools.mcp_adapter import (
        effective_mcp_capabilities,
        load_mcp_tools_async,
        mission_uses_mcp_tools,
    )
    from runtime.tools.registry import registry

    mcp_capabilities = effective_mcp_capabilities(mission)
    if mission_uses_mcp_tools(mcp_capabilities):
        await load_mcp_tools_async(mcp_capabilities)
    if "worker_rag" in mcp_capabilities:
        _warn_missing_rag_tools(
            registry, state.get("mission_id") or mission.get("mission_id") or ""
        )
    return registry.get_langchain_tools(context)
