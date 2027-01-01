"""Platform side of the rag MCP auth: the connection dict carries the
service key as ``X-API-Key`` (the header the rag server checks on REST
and /mcp), from config — never hardcoded — and only for the rag server.
No network: MultiServerMCPClient is faked."""

from __future__ import annotations

import asyncio

from infra.config import settings
from runtime.tools import mcp_adapter
from runtime.tools.mcp_adapter import mcp_connection


def test_rag_connection_sends_configured_key(monkeypatch):
    monkeypatch.setattr(settings, "rag_service_api_key", "k-123")
    conn = mcp_connection("rag", "http://rag:8002/mcp", "streamable_http")
    assert conn == {
        "url": "http://rag:8002/mcp",
        "transport": "streamable_http",
        "headers": {"X-API-Key": "k-123"},
    }


def test_rag_connection_without_key_has_no_headers(monkeypatch):
    monkeypatch.setattr(settings, "rag_service_api_key", "  ")
    conn = mcp_connection("rag", "http://rag:8002/mcp", "streamable_http")
    assert "headers" not in conn


def test_other_servers_never_get_the_rag_key(monkeypatch):
    monkeypatch.setattr(settings, "rag_service_api_key", "k-123")
    for server in ("lark", "hotel"):
        assert "headers" not in mcp_connection(server, "http://x/mcp", "streamable_http")


def test_rag_key_falls_back_to_api_key(monkeypatch):
    from infra.config import Settings

    monkeypatch.delenv("RAG_SERVICE_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "shared-key")
    assert Settings(_env_file=None).rag_service_api_key == "shared-key"
    monkeypatch.setenv("RAG_SERVICE_API_KEY", "own-key")
    assert Settings(_env_file=None).rag_service_api_key == "own-key"


class _FakeClient:
    seen: list = []

    def __init__(self, connections):
        _FakeClient.seen.append(connections)

    async def get_tools(self):
        return []


def test_both_rag_client_paths_send_the_header(monkeypatch):
    import langchain_mcp_adapters.client as lmc

    from runtime import rag_mcp_client

    _FakeClient.seen = []
    monkeypatch.setattr(lmc, "MultiServerMCPClient", _FakeClient)
    monkeypatch.setattr(settings, "rag_service_api_key", "k-xyz")
    monkeypatch.setattr(settings, "rag_mcp_server_url", "http://rag:8002/mcp")
    asyncio.run(mcp_adapter.aload_mcp_tools("rag"))
    asyncio.run(
        rag_mcp_client._refresh_tools(("t", "t"), "http://rag:8002/mcp", "streamable_http")
    )
    rag_mcp_client.reset_rag_tool_cache()
    assert [list(c.values())[0]["headers"] for c in _FakeClient.seen] == [
        {"X-API-Key": "k-xyz"},
        {"X-API-Key": "k-xyz"},
    ]
