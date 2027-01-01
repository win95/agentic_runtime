"""JWT helpers — same contract as the user service (HS256)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt


def decode_access_token(
    token: str, *, secret: str, algorithms: list[str] | None = None
) -> dict:
    return jwt.decode(token, secret, algorithms=algorithms or ["HS256"])


def create_access_token(
    *,
    user_id: str,
    email: str,
    role: str,
    secret: str,
    algorithm: str = "HS256",
    expires_hours: int = 24,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + timedelta(hours=expires_hours),
    }
    return jwt.encode(payload, secret, algorithm=algorithm)