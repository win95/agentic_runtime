"""Tavily web-search tools (Layer 5) — for agent_lark_worker web research."""

from __future__ import annotations

import os

from langchain_core.tools import tool

from runtime.tools.registry import registry

_MAX_SEARCH_RESULTS = 10
_MAX_EXTRACT_URLS = 3
_SEARCH_CONTENT_CHARS = 2000
_EXTRACT_PAGE_CHARS = 6000


def _client():
    """Build an async Tavily client, or raise a clear error when unusable."""
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is not set — add it to .env (see .env.example); "
            "web search stays unavailable until then"
        )
    try:
        from tavily import AsyncTavilyClient
    except ImportError as exc:  # pragma: no cover - missing optional dep
        raise RuntimeError(
            "tavily-python is not installed — run `pip install -r requirements.txt`"
        ) from exc
    return AsyncTavilyClient(api_key=api_key)


@tool
async def tavily_search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    include_answer: bool = False,
) -> dict:
    """Search the web with Tavily; returns titles, URLs and snippets."""
    if not query or not query.strip():
        return {"query": query, "results": [], "error": "query must not be empty",
                "stub": False, "provenance": "tavily:search"}
    count = max(1, min(int(max_results), _MAX_SEARCH_RESULTS))
    depth = search_depth if search_depth in ("basic", "advanced") else "basic"
    client = None
    try:
        client = _client()
        response = await client.search(
            query=query.strip(),
            search_depth=depth,
            max_results=count,
            include_answer=include_answer,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001 — provider failure is data, not a crash
        return {"query": query, "results": [], "error": str(exc)[:500],
                "stub": False, "provenance": "tavily:search"}
    finally:
        if client is not None:
            await client.close()
    results = []
    for item in (response or {}).get("results") or []:
        if not isinstance(item, dict):
            continue
        results.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "content": str(item.get("content") or "")[:_SEARCH_CONTENT_CHARS],
            "score": item.get("score"),
        })
    out: dict = {"query": query, "results": results, "count": len(results),
                 "stub": False, "provenance": "tavily:search"}
    answer = (response or {}).get("answer")
    if include_answer and answer:
        out["answer"] = str(answer)[:_SEARCH_CONTENT_CHARS]
    return out


@tool
async def tavily_extract(
    urls: list[str],
    query: str = "",
    extract_depth: str = "basic",
) -> dict:
    """Fetch the full text of up to 3 web pages with Tavily."""
    cleaned = [u.strip() for u in (urls or []) if isinstance(u, str) and u.strip()]
    if not cleaned:
        return {"urls": [], "pages": [], "error": "urls must not be empty",
                "stub": False, "provenance": "tavily:extract"}
    picked = cleaned[:_MAX_EXTRACT_URLS]
    depth = extract_depth if extract_depth in ("basic", "advanced") else "basic"
    client = None
    try:
        client = _client()
        response = await client.extract(
            urls=picked,
            query=query.strip() or None,
            extract_depth=depth,
            format="markdown",
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001 — provider failure is data, not a crash
        return {"urls": picked, "pages": [], "error": str(exc)[:500],
                "stub": False, "provenance": "tavily:extract"}
    finally:
        if client is not None:
            await client.close()
    pages = []
    for item in (response or {}).get("results") or []:
        if not isinstance(item, dict):
            continue
        pages.append({
            "url": item.get("url") or "",
            "content": str(item.get("raw_content") or "")[:_EXTRACT_PAGE_CHARS],
        })
    failed = (response or {}).get("failed_results") or []
    return {"urls": picked, "pages": pages, "failed": failed,
            "stub": False, "provenance": "tavily:extract"}


# Register both tools under the web-research capability — read-only (Layer 4).
registry.register(tavily_search, capability="web_research",
                  permission="web:read", timeout_seconds=60, read_only=True)
registry.register(tavily_extract, capability="web_research",
                  permission="web:read", timeout_seconds=90, read_only=True)
