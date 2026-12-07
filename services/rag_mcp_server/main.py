"""RAG MCP service — FastAPI REST + mounted MCP tools."""

from __future__ import annotations

from fastapi import FastAPI

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.mcp.server import mcp
from services.rag_mcp_server.rag.app.routers import documents, internal_ops, ontology


def create_app() -> FastAPI:
    app = FastAPI(title="rag-mcp-server", version="0.1.0")
    app.include_router(documents.router)
    app.include_router(ontology.router)
    app.include_router(internal_ops.router)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    mount_path = settings.mcp_mount_path.rstrip("/") or "/mcp"
    if hasattr(mcp, "streamable_http_app") and settings.mcp_transport == "streamable_http":
        app.mount(mount_path, mcp.streamable_http_app())
    elif hasattr(mcp, "sse_app"):
        app.mount(mount_path, mcp.sse_app())
    return app


app = create_app()