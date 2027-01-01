"""Pytest never reaches a real service (AR-21) — guard tests.

``tests/conftest.py`` overrides every external endpoint / credential a
dev ``.env`` holds and installs a socket guard. These tests prove both
layers: settings are neutralized, and a real call to the LLM base URL
the ``.env`` configures (or to Neo4j / Qdrant / MinIO) is refused
before it leaves the process. Their own (intentional) refusals are
removed from the session report so the summary counts only leaks.
"""

from __future__ import annotations

import socket

import httpx
import pytest
from dotenv import dotenv_values

from tests import conftest as guard

pytestmark = pytest.mark.skipif(guard.LIVE_TESTS, reason="guard is off for live runs")


@pytest.fixture()
def expected_refusals():
    """Refusals made on purpose here are dropped from the session report."""
    start = len(guard.BLOCKED_CONNECTIONS)
    yield
    del guard.BLOCKED_CONNECTIONS[start:]


def test_settings_point_nowhere():
    from infra.config import settings

    assert settings.llm_api_base == guard.UNREACHABLE_HTTP
    assert settings.resolved_llm_api_base == guard.UNREACHABLE_HTTP
    assert settings.resolved_embedding_api_base == guard.UNREACHABLE_HTTP
    assert settings.llm_provider == "litellm"
    for secret in (
        "llm_api_key",
        "embedding_api_key",
        "cloudflare_api_token",
        "neo4j_password",
        "qdrant_api_key",
        "minio_secret_key",
        "tavily_api_key",
    ):
        assert getattr(settings, secret, "") == "", secret
    assert settings.neo4j_uri == "bolt://127.0.0.1:9"
    assert settings.qdrant_url == guard.UNREACHABLE_HTTP
    assert settings.minio_endpoint == "127.0.0.1:9"


def test_http_call_to_configured_llm_base_is_blocked(expected_refusals):
    """The .env LLM base URL (e.g. the LiteLLM proxy) is unreachable."""
    base = (dotenv_values(".env").get("LLM_API_BASE") or "").strip() or "http://192.0.2.1:4000"
    with pytest.raises(httpx.ConnectError):
        httpx.get(base.rstrip("/") + "/models", timeout=2)
    assert guard.BLOCKED_CONNECTIONS, "the guard did not see the attempt"


def test_app_llm_client_cannot_reach_a_model(expected_refusals):
    """The app's own chat client fails without any network round trip."""
    from infra.config import settings
    from runtime.llm_factory import build_chat_model

    cfg = settings.model_copy(update={"llm_api_key": "test-only", "llm_model": "m"})
    model = build_chat_model(cfg, max_tokens=5)
    with pytest.raises(Exception) as exc_info:
        model.invoke("hi")
    assert "Connection" in type(exc_info.value).__name__ or "connect" in str(
        exc_info.value
    ).lower()
    blocked_ports = {port for _host, port, _where in guard.BLOCKED_CONNECTIONS}
    assert 9 in blocked_ports


@pytest.mark.parametrize(
    "address",
    [
        ("127.0.0.1", 7687),  # Neo4j bolt
        ("127.0.0.1", 6333),  # Qdrant
        ("127.0.0.1", 9000),  # MinIO
        ("127.0.0.1", 4000),  # LiteLLM on loopback
        ("192.0.2.1", 443),  # any non-loopback host
    ],
)
def test_dev_stack_and_external_sockets_are_refused(address, expected_refusals):
    with pytest.raises(guard.ExternalNetworkBlocked):
        socket.create_connection(address, timeout=1)


def test_dns_for_external_names_is_refused(expected_refusals):
    with pytest.raises(guard.ExternalNetworkBlocked):
        socket.getaddrinfo("api.cloudflare.com", 443)


def test_loopback_test_servers_still_work():
    """In-process servers on ephemeral loopback ports are allowed."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        client = socket.create_connection(server.getsockname(), timeout=1)
        client.close()
    finally:
        server.close()


@pytest.mark.live
def test_live_marker_runs_only_when_opted_in():
    import os

    assert os.environ.get("AGENTIC_LIVE_TESTS") == "1"
