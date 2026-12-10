"""Tavily web-search tools (Layer 5) — for agent_lark_worker web research."""

from __future__ import annotations

import os

from langchain_core.tools import tool

from runtime.tools.registry import registry

_MAX_SEARCH_RESULTS = 10
_MAX_EXTRACT_URLS = 3
_SEARCH_CONTENT_CHARS = 2000
# Default per-page cap; the live value comes from config
# (TAVILY_EXTRACT_PAGE_CHARS, see _extract_page_chars).
_EXTRACT_PAGE_CHARS = 10000


def _extract_page_chars() -> int:
    """Per-page char cap for tavily_extract: config, else the default."""
    try:
        from app.config import settings

        value = int(getattr(settings, "tavily_extract_page_chars", _EXTRACT_PAGE_CHARS))
        return value if value > 0 else _EXTRACT_PAGE_CHARS
    except Exception:  # noqa: BLE001 — config unreadable: default
        return _EXTRACT_PAGE_CHARS


_QUERY_FILTERED_NOTE = (
    "content was filtered to the chunks most relevant to `query` and may "
    "miss rows of long tables; call tavily_extract again WITHOUT `query` "
    "to get the full page"
)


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
    offset: int = 0,
) -> dict:
    """Fetch the text of up to 3 web pages with Tavily.

    Omit `query` to get the FULL page (whole tables, all years). With a
    `query`, Tavily returns only the few chunks most relevant to it, so
    long tables come back partial. Each page returns at most a fixed
    number of characters; a longer page says `truncated` with
    `total_chars` — call again with `offset` (a character position,
    e.g. total_chars minus the page size for the newest rows at the end)
    to read another window of it.
    """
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
    cap = _extract_page_chars()
    try:
        offset_int = int(offset or 0)
    except (TypeError, ValueError):
        return {"urls": picked, "pages": [], "error": f"offset must be an integer, got {offset!r}",
                "stub": False, "provenance": "tavily:extract"}
    pages = []
    for item in (response or {}).get("results") or []:
        if not isinstance(item, dict):
            continue
        raw = str(item.get("raw_content") or "")
        start = max(0, min(offset_int, len(raw)))
        # truncated is True only while more content remains: a worker
        # paging on it must stop on the final window, not loop forever.
        has_more = len(raw) > start + cap
        page = {"url": item.get("url") or "", "content": raw[start:start + cap]}
        if start or has_more:
            page["truncated"] = has_more
            page["total_chars"] = len(raw)
            page["offset"] = start
            if has_more:
                page["next_offset"] = start + cap
        pages.append(page)
    failed = (response or {}).get("failed_results") or []
    out = {"urls": picked, "pages": pages, "failed": failed,
           "stub": False, "provenance": "tavily:extract"}
    if query and query.strip():
        out["note"] = _QUERY_FILTERED_NOTE
    return out


# Register both tools under the web-research capability — read-only (Layer 4).
registry.register(tavily_search, capability="web_research",
                  permission="web:read", timeout_seconds=60, read_only=True)
registry.register(tavily_extract, capability="web_research",
                  permission="web:read", timeout_seconds=90, read_only=True)
