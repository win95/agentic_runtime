"""User service app — FastAPI entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from services.user_service.routers import admin, auth, crm_authz, permissions


def create_app() -> FastAPI:
    app = FastAPI(title="user-service", version="0.1.0")
    app.include_router(auth.router)
    app.include_router(admin.router)
    app.include_router(permissions.router)
    app.include_router(crm_authz.router)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()
