"""FastAPI dependencies — JWT + API key + RAG document service binding."""

from __future__ import annotations

import logging
import secrets
from types import SimpleNamespace

import jwt
from fastapi import Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from services.rag_mcp_server.auth import decode_access_token
from services.rag_mcp_server.config import settings
from services.rag_mcp_server.db import get_async_db, get_db
from services.rag_mcp_server.rag.app.services import document_service

logger = logging.getLogger(__name__)
_warned_api_key = False


def decode_bearer_token(authorization: str | None) -> dict | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    if not settings.jwt_secret:
        return None
    try:
        return decode_access_token(
            authorization[7:],
            secret=settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from None


async def require_api_key(x_api_key: str | None = Header(default=None)) -> str | None:
    global _warned_api_key
    expected = settings.api_key
    if not expected:
        if settings.environment != "dev":
            raise HTTPException(
                status_code=401, detail="API_KEY is not configured (ENVIRONMENT != dev)"
            )
        if not _warned_api_key:
            logger.warning("API_KEY empty — auth disabled (dev only)")
            _warned_api_key = True
        return None
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key


async def get_current_user(
    authorization: str | None = Header(default=None),
) -> dict | None:
    return decode_bearer_token(authorization)


async def require_api_key_or_user(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict | None:
    user = decode_bearer_token(authorization)
    if user is not None:
        return user
    await require_api_key(x_api_key)
    return None


def _bind_service(mod, db, *names: str) -> SimpleNamespace:
    return SimpleNamespace(**{name: getattr(mod, name) for name in names}, db=db)


def get_document_service(
    db: AsyncSession = Depends(get_async_db),
) -> SimpleNamespace:
    return _bind_service(
        document_service,
        db,
        "check_access",
        "upload_document",
        "upload_new_version",
        "get_document",
        "get_version",
        "download",
        "list_documents",
        "grant_access",
    )


__all__ = [
    "decode_bearer_token",
    "require_api_key",
    "get_current_user",
    "require_api_key_or_user",
    "get_document_service",
    "get_db",
    "get_async_db",
]