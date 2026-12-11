"""Admin UI — standalone FastAPI service (kỳ 1: read-only monitor)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from services.admin_ui import routes
from services.admin_ui.config import get_settings

_PLACEHOLDER_HTML = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>Admin UI — agentic-runtime</title></head>
<body>
<h1>Admin UI (kỳ 1 — chỉ đọc)</h1>
<p>Frontend tĩnh chưa được build: <code>services/admin_ui/static/index.html</code> chưa có.</p>
<p>API đọc vẫn chạy — thử <a href="/api/health">/api/health</a> và
<a href="/api/overview">/api/overview</a>. Contract đầy đủ:
<code>services/admin_ui/API_CONTRACT.md</code>.</p>
</body></html>
"""


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="admin-ui", version="0.1.0")
    app.include_router(routes.router)

    static_dir = settings.static_dir
    index = static_dir / "index.html"
    if index.is_file():
        # Mounted AFTER the /api router, so /api/* is matched first.
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    else:

        @app.get("/", response_class=HTMLResponse)
        def root_placeholder() -> str:
            return _PLACEHOLDER_HTML

    return app


app = create_app()
