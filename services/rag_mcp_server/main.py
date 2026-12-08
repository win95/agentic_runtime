"""RAG MCP service — FastAPI REST + MCP tools (streamable HTTP).

MCP is served at exactly ``settings.mcp_mount_path`` (default ``/mcp``,
the ``RAG_MCP_SERVER_URL`` the platform calls). It is NOT mounted as a
sub-app: ``app.mount("/mcp", mcp.streamable_http_app())`` stacks the
sub-app's own ``/mcp`` route under the mount (real path ``/mcp/mcp``;
``/mcp`` answers 307 -> ``/mcp/`` -> 404), and a mounted sub-app's
lifespan never runs, so the session manager's task group is never
started ("Task group is not initialized"). Instead one route serves the
transport and the FastAPI lifespan runs a fresh session manager per
app start.

Auth: the MCP route requires the service API key (``RAG_SERVICE_API_KEY``,
falling back to ``API_KEY`` — ``settings.api_key``) as ``X-API-Key``, the
same header the REST routes check (``dependencies.require_api_key``);
``Authorization: Bearer <key>`` is accepted too. Same empty-key rule as
REST: refused outside ENVIRONMENT=dev, open (with one warning) in dev.
``/health`` stays open.
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.routing import Route

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.mcp.server import mcp
from services.rag_mcp_server.rag.app.routers import documents, internal_ops, ontology

logger = logging.getLogger(__name__)
_warned_empty_key = False


def _mcp_auth_error(scope) -> str | None:
    """None when the request may use MCP, else the 401 detail."""
    global _warned_empty_key
    expected = settings.api_key
    if not expected:
        if settings.environment != "dev":
            return "API_KEY is not configured (ENVIRONMENT != dev)"
        if not _warned_empty_key:
            logger.warning("RAG service API key empty — MCP auth disabled (dev only)")
            _warned_empty_key = True
        return None
    headers = {
        k.decode("latin-1").lower(): v.decode("latin-1")
        for k, v in scope.get("headers") or []
    }
    supplied = headers.get("x-api-key")
    if not supplied:
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, expected):
        return "Invalid or missing API key"
    return None


class _KeyGate:
    """ASGI wrapper: refuse the request with 401 unless the API key matches."""

    def __init__(self, inner) -> None:
        self.inner = inner

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            detail = _mcp_auth_error(scope)
            if detail is not None:
                await JSONResponse({"detail": detail}, status_code=401)(scope, receive, send)
                return
        await self.inner(scope, receive, send)


class _McpEndpoint:
    """ASGI endpoint: API-key gate, then the streamable-HTTP session manager."""

    def __init__(self) -> None:
        self.manager: StreamableHTTPSessionManager | None = None

    def new_manager(self) -> StreamableHTTPSessionManager:
        # Host-header (DNS-rebinding) protection is off: FastMCP's default
        # host 127.0.0.1 would allow only localhost Host headers, refusing
        # the platform's container-to-container calls
        # (Host: rag-mcp-server:8002). The API-key gate above protects
        # the endpoint instead.
        self.manager = StreamableHTTPSessionManager(
            app=mcp._mcp_server,
            json_response=mcp.settings.json_response,
            stateless=mcp.settings.stateless_http,
            security_settings=TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            ),
        )
        return self.manager

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            detail = _mcp_auth_error(scope)
            if detail is not None:
                await JSONResponse({"detail": detail}, status_code=401)(scope, receive, send)
                return
        if self.manager is None:
            await JSONResponse({"detail": "MCP not started"}, status_code=503)(scope, receive, send)
            return
        await self.manager.handle_request(scope, receive, send)


def create_app() -> FastAPI:
    endpoint = _McpEndpoint()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # A session manager's run() may be entered once: a fresh one per
        # app start (tests start the same app more than once).
        async with endpoint.new_manager().run():
            yield
        endpoint.manager = None

    app = FastAPI(title="rag-mcp-server", version="0.1.0", lifespan=lifespan)
    app.include_router(documents.router)
    app.include_router(ontology.router)
    app.include_router(internal_ops.router)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    mcp_path = "/" + (settings.mcp_mount_path.strip("/") or "mcp")
    if settings.mcp_transport == "streamable_http":
        app.router.routes.append(Route(mcp_path, endpoint=endpoint))
    else:
        # Legacy SSE transport (not used by compose): its sub-app has no
        # lifespan to run, so a mount works — behind the same key gate.
        app.mount(mcp_path, _KeyGate(mcp.sse_app()))
    return app


app = create_app()
