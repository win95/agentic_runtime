"""Tavily tools — no live API (mocked client)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import runtime.tools  # noqa: F401 — registers tools
from runtime.tools.tavily_tools import tavily_extract, tavily_search


def _async_client(**returns):
    client = MagicMock()
    for name, payload in returns.items():
        mock = AsyncMock(return_value=payload)
        setattr(client, name, mock)
    client.close = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_tavily_search_missing_key_no_secret_leak(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    out = await tavily_search.ainvoke({"query": "coffee prices"})
    assert out["results"] == []
    assert "TAVILY_API_KEY" in out["error"]
    assert "super-secret" not in (out.get("error") or "")


@pytest.mark.asyncio
async def test_tavily_search_defaults_basic_depth(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "super-secret-key")
    client = _async_client(search={"results": []})
    with patch("tavily.AsyncTavilyClient", return_value=client):
        await tavily_search.ainvoke({"query": "test"})
    client.search.assert_awaited_once()
    assert client.search.await_args.kwargs["search_depth"] == "basic"
    assert "super-secret" not in str(client.search.await_args)


@pytest.mark.asyncio
async def test_tavily_search_mock_client(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    client = _async_client(search={
        "results": [
            {"title": "A", "url": "https://a", "content": "snippet", "score": 0.9}
        ],
        "answer": "summary",
    })
    with patch("tavily.AsyncTavilyClient", return_value=client):
        out = await tavily_search.ainvoke(
            {"query": "robusta", "include_answer": True, "max_results": 3}
        )
    assert out["count"] == 1
    assert out["results"][0]["url"] == "https://a"
    assert out.get("answer")


@pytest.mark.asyncio
async def test_tavily_extract_mock_client_basic(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    client = _async_client(extract={
        "results": [{"url": "https://a", "raw_content": "# Title\nbody"}],
        "failed_results": [],
    })
    with patch("tavily.AsyncTavilyClient", return_value=client):
        out = await tavily_extract.ainvoke({"urls": ["https://a"]})
    assert client.extract.await_args.kwargs["extract_depth"] == "basic"
    assert out["pages"][0]["content"].startswith("# Title")
