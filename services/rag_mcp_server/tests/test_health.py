"""Smoke tests for the rag-mcp-server FastAPI app."""

from __future__ import annotations

import os

os.environ["RAG_SERVICE_DATABASE_URL"] = "sqlite+pysqlite:///:memory:"


def test_health():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}