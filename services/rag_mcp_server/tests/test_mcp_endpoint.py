"""rag-mcp-server MCP endpoint: route, lifespan and API-key gate.

In-process only (Starlette TestClient, no network, no DB query, no
LLM). Pins the post-split fixes:
  - MCP answers at exactly ``/mcp`` (the platform's RAG_MCP_SERVER_URL),
    not ``/mcp/mcp`` behind a 307 redirect;
  - the session manager is started by the app lifespan (an
    ``initialize`` works; no "Task group is not initialized");
  - ``/mcp`` requires the service key (X-API-Key or Bearer), ``/health``
    stays open;
  - the app can start more than once (fresh session manager per start).
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("RAG_SERVICE_DATABASE_URL", "sqlite+pysqlite:///:memory:")
os.environ.setdefault("RAG_SERVICE_ASYNC_DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

KEY = "test-rag-key-not-a-secret"
ACCEPT = {"Accept": "application/json, text/event-stream"}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "0"},
    },
}


def _rpc_result(response) -> dict:
    """JSON-RPC body from a JSON or an SSE (``data:`` line) response."""
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[len("data:"):].strip())
    raise AssertionError(f"no JSON-RPC payload in {response.text[:200]!r}")


@pytest.fixture()
def rag_app(monkeypatch):
    from services.rag_mcp_server import main
    from services.rag_mcp_server.config import settings

    monkeypatch.setattr(settings, "api_key", KEY)
    monkeypatch.setattr(settings, "environment", "production")
    return main.create_app()


def _initialize(client, headers) -> tuple[object, str | None]:
    response = client.post("/mcp", json=INIT, headers={**ACCEPT, **headers})
    return response, response.headers.get("mcp-session-id")


def test_health_is_open(rag_app):
    with TestClient(rag_app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_mcp_without_key_is_401(rag_app):
    with TestClient(rag_app) as client:
        response, _ = _initialize(client, {})
        assert response.status_code == 401
        response, _ = _initialize(client, {"X-API-Key": "wrong"})
        assert response.status_code == 401
        response, _ = _initialize(client, {"Authorization": "Bearer wrong"})
        assert response.status_code == 401


def test_mcp_served_at_exact_path_with_key_and_lists_tools(rag_app):
    with TestClient(rag_app, follow_redirects=False) as client:
        response, session_id = _initialize(client, {"X-API-Key": KEY})
        # Exactly /mcp: no redirect to /mcp/ and no /mcp/mcp sub-route.
        assert response.status_code == 200, response.text
        assert session_id
        assert _rpc_result(response)["result"]["serverInfo"]
        headers = {**ACCEPT, "X-API-Key": KEY, "mcp-session-id": session_id}
        client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=headers,
        )
        listed = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers=headers,
        )
        assert listed.status_code == 200, listed.text
        names = {t["name"] for t in _rpc_result(listed)["result"]["tools"]}
        assert {"search_worker_documents", "rag_vector_search", "rag_hybrid_search"} <= names
        assert client.post("/mcp/mcp", json=INIT, headers={**ACCEPT, "X-API-Key": KEY}
                           ).status_code == 404


def test_mcp_accepts_bearer_key(rag_app):
    with TestClient(rag_app) as client:
        response, session_id = _initialize(client, {"Authorization": f"Bearer {KEY}"})
        assert response.status_code == 200, response.text
        assert session_id


def test_app_restarts_with_fresh_session_manager(rag_app):
    for _ in range(2):
        with TestClient(rag_app) as client:
            response, _ = _initialize(client, {"X-API-Key": KEY})
            assert response.status_code == 200, response.text


def test_empty_key_refused_outside_dev(monkeypatch):
    from services.rag_mcp_server import main
    from services.rag_mcp_server.config import settings

    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "environment", "production")
    with TestClient(main.create_app()) as client:
        response, _ = _initialize(client, {})
        assert response.status_code == 401
        assert client.get("/health").status_code == 200
