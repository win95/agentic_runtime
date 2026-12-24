"""Async client for RAG MCP tools (hybrid / vector search)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from infra.config import settings

logger = logging.getLogger(__name__)

# Tool-list TTL: the list changes only when the rag server is redeployed
# with different tools. 300 s bounds staleness while covering a whole
# Lark chat burst (SessionStart per turn + hybrid->vector fallback).
_TOOL_CACHE_TTL_SECONDS = 300.0
# Guard against unbounded growth if the URL is ever reconfigured
# repeatedly (in practice there is exactly one entry).
_TOOL_CACHE_MAX_ENTRIES = 8


@dataclass
class _CachedTools:
    client: Any
    tools: dict[str, Any]
    fetched_at: float = field(default_factory=time.monotonic)


_TOOL_CACHE: dict[tuple[str, str], _CachedTools] = {}
_CACHE_STATS: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "refreshes": 0,
    "invalidations": 0,
}

# asyncio.Lock binds to the loop that first uses it (Python 3.12), and
# the worker runs each Celery task on a fresh loop (asyncio.run per
# task), so the lock is recreated whenever the running loop changes.
_fetch_lock: asyncio.Lock | None = None
_fetch_lock_loop: asyncio.AbstractEventLoop | None = None


def _get_fetch_lock() -> asyncio.Lock:
    global _fetch_lock, _fetch_lock_loop
    loop = asyncio.get_running_loop()
    if _fetch_lock is None or _fetch_lock_loop is not loop:
        _fetch_lock = asyncio.Lock()
        _fetch_lock_loop = loop
    return _fetch_lock


def rag_tool_cache_stats() -> dict[str, int]:
    """Cache counters for live verification (hits/misses/refreshes/...)."""
    return {**_CACHE_STATS, "entries": len(_TOOL_CACHE)}


def reset_rag_tool_cache() -> None:
    """Drop all cached tools and reset counters (tests / manual recovery)."""
    _TOOL_CACHE.clear()
    for key in _CACHE_STATS:
        _CACHE_STATS[key] = 0


def _rag_connection() -> tuple[str, str]:
    url = (settings.rag_mcp_server_url or "").strip()
    if not url:
        raise RuntimeError("RAG_MCP_SERVER_URL is not configured")
    return url, settings.rag_mcp_transport


def _invalidate_cache(key: tuple[str, str], *, reason: str) -> None:
    if _TOOL_CACHE.pop(key, None) is not None:
        _CACHE_STATS["invalidations"] += 1
        logger.warning("rag-mcp tool cache invalidated (%s)", reason)


async def _refresh_tools(
    key: tuple[str, str], url: str, transport: str
) -> _CachedTools:
    """List tools from the rag server and store them under ``key``."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    from runtime.tools.mcp_adapter import mcp_connection

    _CACHE_STATS["misses"] += 1
    client = MultiServerMCPClient({"rag": mcp_connection("rag", url, transport)})
    try:
        tools = await client.get_tools()
    except Exception:
        _TOOL_CACHE.pop(key, None)
        raise
    entry = _CachedTools(
        client=client, tools={t.name: t for t in tools}, fetched_at=time.monotonic()
    )
    if len(_TOOL_CACHE) >= _TOOL_CACHE_MAX_ENTRIES and key not in _TOOL_CACHE:
        oldest = min(_TOOL_CACHE, key=lambda k: _TOOL_CACHE[k].fetched_at)
        _TOOL_CACHE.pop(oldest, None)
    _TOOL_CACHE[key] = entry
    _CACHE_STATS["refreshes"] += 1
    logger.info(
        "rag-mcp tool cache refresh (url=%s tools=%d)", url, len(entry.tools)
    )
    return entry


async def _get_tool(tool_name: str, key: tuple[str, str]) -> Any:
    """Return the cached LangChain tool handle for ``tool_name``."""
    url, transport = key
    entry = _TOOL_CACHE.get(key)
    if entry is not None:
        age = time.monotonic() - entry.fetched_at
        tool = entry.tools.get(tool_name)
        if tool is not None and age < _TOOL_CACHE_TTL_SECONDS:
            _CACHE_STATS["hits"] += 1
            logger.debug(
                "rag-mcp tool cache hit (tool=%s age=%.1fs)", tool_name, age
            )
            return tool
        # Stale entry, or the tool is not in the cached list (server may
        # have redeployed with new tools): refresh once below instead of
        # raising from a possibly outdated list.

    async with _get_fetch_lock():
        # Re-check: another coroutine may have refreshed while we waited.
        entry = _TOOL_CACHE.get(key)
        if entry is not None:
            age = time.monotonic() - entry.fetched_at
            tool = entry.tools.get(tool_name)
            if tool is not None and age < _TOOL_CACHE_TTL_SECONDS:
                _CACHE_STATS["hits"] += 1
                logger.debug(
                    "rag-mcp tool cache hit (tool=%s age=%.1fs)", tool_name, age
                )
                return tool
        entry = await _refresh_tools(key, url, transport)

    tool = entry.tools.get(tool_name)
    if tool is None:
        raise RuntimeError(f"RAG MCP tool {tool_name!r} not served at {url}")
    return tool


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
    url, transport = _rag_connection()
    key = (url, transport)
    tool = await _get_tool(tool_name, key)
    try:
        result = await tool.ainvoke(arguments)
    except Exception:
        # The handle itself is stateless (each ainvoke opens its own
        # session), but drop the entry so the next call re-lists — the
        # old code re-listed on every call, so this keeps the failure
        # path identical and self-heals after a server restart/redeploy.
        _invalidate_cache(key, reason=f"ainvoke failed for {tool_name!r}")
        raise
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
