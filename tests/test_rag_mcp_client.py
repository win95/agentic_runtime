"""Process-level tool cache for runtime.rag_mcp_client (RAG MCP point 2).

No real MCP/RAG server is involved: a fake MultiServerMCPClient counts
constructions and get_tools() calls so the tests prove the pool skips
the list_tools round-trip on cache hits, refreshes after TTL expiry,
and never serves a dead/stale entry.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from infra.config import settings
from runtime import rag_mcp_client
from runtime.rag_mcp_client import (
    ainvoke_rag_tool,
    arag_hybrid_search,
    arag_vector_search,
    rag_tool_cache_stats,
    reset_rag_tool_cache,
)

RAG_URL = "http://127.0.0.1:9/rag"


class _FakeTool:
    def __init__(self, name: str, payload: dict | None = None):
        self.name = name
        self.calls: list[dict] = []
        self.payload = payload if payload is not None else {"docs": [{"id": name}]}
        self.error: Exception | None = None

    async def ainvoke(self, arguments: dict) -> dict:
        self.calls.append(dict(arguments))
        if self.error is not None:
            raise self.error
        return dict(self.payload)


class _FakeClient:
    """Counts constructions + get_tools() calls; serves _FakeTools."""

    instances: list[_FakeClient] = []
    get_tools_calls: int = 0
    # Tool names served by the next get_tools(); tests mutate this.
    tool_names: list[str] = ["rag_hybrid_search", "rag_vector_search"]
    fail_get_tools: Exception | None = None
    tools_by_name: dict[str, _FakeTool] = {}

    def __init__(self, connections: dict):
        self.connections = connections
        type(self).instances.append(self)

    async def get_tools(self) -> list[_FakeTool]:
        type(self).get_tools_calls += 1
        if type(self).fail_get_tools is not None:
            raise type(self).fail_get_tools
        tools = []
        for name in type(self).tool_names:
            tool = type(self).tools_by_name.get(name)
            if tool is None:
                tool = _FakeTool(name)
                type(self).tools_by_name[name] = tool
            tools.append(tool)
        return tools

    @classmethod
    def reset(cls) -> None:
        cls.instances.clear()
        cls.get_tools_calls = 0
        cls.tool_names = ["rag_hybrid_search", "rag_vector_search"]
        cls.fail_get_tools = None
        cls.tools_by_name = {}


@pytest.fixture(autouse=True)
def _fake_rag(monkeypatch):
    monkeypatch.setattr(settings, "rag_mcp_server_url", RAG_URL)
    monkeypatch.setattr(settings, "rag_mcp_transport", "streamable_http")
    monkeypatch.setattr(
        "langchain_mcp_adapters.client.MultiServerMCPClient", _FakeClient
    )
    _FakeClient.reset()
    reset_rag_tool_cache()
    yield
    reset_rag_tool_cache()
    _FakeClient.reset()


async def test_second_call_within_ttl_reuses_tools():
    first = await ainvoke_rag_tool("rag_vector_search", {"query": "q", "limit": 3})
    second = await ainvoke_rag_tool("rag_hybrid_search", {"query": "q2", "limit": 6})
    assert first == {"docs": [{"id": "rag_vector_search"}]}
    assert second == {"docs": [{"id": "rag_hybrid_search"}]}
    # One client + one get_tools() for two invocations (different tools).
    assert len(_FakeClient.instances) == 1
    assert _FakeClient.get_tools_calls == 1
    stats = rag_tool_cache_stats()
    assert stats["hits"] == 1
    assert stats["refreshes"] == 1
    assert stats["entries"] == 1


async def test_hybrid_and_vector_helpers_pass_args_through():
    await arag_hybrid_search(
        "hello", collection_name="docs", query_plan=True, limit=4
    )
    await arag_vector_search("hello", collection_name="docs", limit=7)
    assert _FakeClient.get_tools_calls == 1
    hybrid = _FakeClient.tools_by_name["rag_hybrid_search"]
    vector = _FakeClient.tools_by_name["rag_vector_search"]
    assert hybrid.calls == [
        {
            "query": "hello",
            "limit": 4,
            "query_plan": True,
            "collection_name": "docs",
        }
    ]
    assert vector.calls == [
        {"query": "hello", "limit": 7, "collection_name": "docs"}
    ]


async def test_ttl_expiry_refreshes(monkeypatch):
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 1
    monkeypatch.setattr(rag_mcp_client, "_TOOL_CACHE_TTL_SECONDS", 0.0)
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 2
    assert len(_FakeClient.instances) == 2


async def test_get_tools_failure_raises_and_does_not_poison_cache():
    _FakeClient.fail_get_tools = ConnectionError("rag server down")
    with pytest.raises(ConnectionError, match="rag server down"):
        await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert rag_tool_cache_stats()["entries"] == 0
    # Next call retries fresh instead of serving a failed/empty entry.
    _FakeClient.fail_get_tools = None
    result = await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert result == {"docs": [{"id": "rag_vector_search"}]}
    assert _FakeClient.get_tools_calls == 2


async def test_tool_missing_forces_one_refresh_then_raises():
    _FakeClient.tool_names = ["rag_vector_search"]
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 1
    # Hybrid is missing from the cached list: exactly one forced refresh,
    # then the same RuntimeError the old always-fresh code raised.
    with pytest.raises(RuntimeError, match="not served"):
        await ainvoke_rag_tool("rag_hybrid_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 2


async def test_tool_missing_after_refresh_is_not_cached_as_absent():
    # Server redeploys mid-TTL and gains the tool: the forced refresh
    # on a cache-hit miss must find it.
    _FakeClient.tool_names = ["rag_vector_search"]
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    _FakeClient.tool_names = ["rag_hybrid_search", "rag_vector_search"]
    result = await ainvoke_rag_tool("rag_hybrid_search", {"query": "q"})
    assert result == {"docs": [{"id": "rag_hybrid_search"}]}
    assert _FakeClient.get_tools_calls == 2


async def test_ainvoke_failure_invalidates_cache():
    tool = _FakeTool("rag_vector_search")
    tool.error = ConnectionError("connection reset")
    _FakeClient.tools_by_name["rag_vector_search"] = tool
    with pytest.raises(ConnectionError, match="connection reset"):
        await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert rag_tool_cache_stats()["entries"] == 0
    assert rag_tool_cache_stats()["invalidations"] == 1
    # Next call re-lists (same as the old code, which listed every time).
    tool.error = None
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 2


async def test_unconfigured_url_raises_without_touching_client(monkeypatch):
    monkeypatch.setattr(settings, "rag_mcp_server_url", "  ")
    with pytest.raises(RuntimeError, match="RAG_MCP_SERVER_URL"):
        await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 0
    assert len(_FakeClient.instances) == 0


async def test_url_change_uses_separate_cache_entry(monkeypatch):
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    monkeypatch.setattr(settings, "rag_mcp_server_url", "http://127.0.0.1:9/other")
    await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
    assert _FakeClient.get_tools_calls == 2
    assert rag_tool_cache_stats()["entries"] == 2


def test_cache_survives_fresh_event_loops_like_worker_tasks():
    """The worker runs each Celery task on a fresh asyncio.run() loop.

    Cached tool handles must work across loops (they hold only the
    connection config; each ainvoke opens its own session), and the
    fetch lock must not stay bound to a dead loop.
    """
    errors: list[BaseException] = []

    def _run_twice() -> None:
        import asyncio

        async def _main() -> None:
            await ainvoke_rag_tool("rag_vector_search", {"query": "q"})
            await ainvoke_rag_tool("rag_vector_search", {"query": "q"})

        try:
            asyncio.run(_main())  # loop 1
            asyncio.run(_main())  # loop 2 (fresh, like the next task)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run_twice)
    thread.start()
    thread.join(timeout=30)
    assert not errors
    # Two loops, four invocations, but still a single get_tools().
    assert _FakeClient.get_tools_calls == 1
    assert rag_tool_cache_stats()["hits"] == 3


async def test_string_tool_result_is_parsed_as_before():
    """_parse_tool_result behaviour is unchanged by the pool."""

    class _StringTool(_FakeTool):
        def __init__(self, name: str, raw: Any):
            super().__init__(name)
            self.raw = raw

        async def ainvoke(self, arguments: dict) -> Any:
            self.calls.append(dict(arguments))
            return self.raw

    tool = _StringTool("rag_vector_search", '{"docs": [{"id": "x"}]}')
    _FakeClient.tools_by_name["rag_vector_search"] = tool
    assert await ainvoke_rag_tool("rag_vector_search", {"query": "q"}) == {
        "docs": [{"id": "x"}]
    }
    # Cached tool, second call: garbage string becomes {"error": ...}.
    tool.raw = "not json at all"
    assert await ainvoke_rag_tool("rag_vector_search", {"query": "q"}) == {
        "error": "not json at all"
    }
    assert _FakeClient.get_tools_calls == 1
