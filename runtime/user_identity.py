"""Readable identity of the user a run belongs to (agent prompt line).

``executions.user_id`` is a user-service UUID — opaque to the model.
The Lark sync stores the sender's profile on that user (display name,
contact email from the Lark contact API; linked Lark identities), so
the worker can tell the agent *who* it is talking to:

    Current user: Nguyễn Văn A (email: a@corp.vn; role: user;
    Lark open_id: ou_...; user_id: 9b99...) — the authenticated user
    talking to you.

Trusted source only: the user_id comes from the execution row and the
profile from the user service (service key) — never from the run's
input. Graceful: no service key, user service down, or no profile yet
→ the line falls back to the bare user_id exactly as before.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

# Profiles change rarely; one lookup per user per this many seconds
# per worker process (a failed lookup is cached too, shorter).
PROFILE_CACHE_SECONDS = 300.0
PROFILE_FAILURE_CACHE_SECONDS = 60.0
_LOOKUP_TIMEOUT_SECONDS = 2.0
_NAME_MAX_CHARS = 80

_cache: dict[str, tuple[float, dict | None]] = {}
_lock = threading.Lock()


def _clean(value, limit: int = _NAME_MAX_CHARS) -> str:
    """One line, clipped — a display name is user-controlled text."""
    text = " ".join(str(value or "").split())
    text = text.replace("<", "").replace(">", "")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def fetch_user_profile(user_id: str) -> dict | None:
    """GET /admin/users/{id}/profile on the user service (cached)."""
    if not user_id:
        return None
    from app.config import settings

    if not settings.user_service_api_key or not settings.user_service_url:
        return None
    now = time.monotonic()
    with _lock:
        hit = _cache.get(user_id)
        if hit is not None and hit[0] > now:
            return hit[1]
    profile: dict | None = None
    try:
        import httpx

        resp = httpx.get(
            f"{settings.user_service_url.rstrip('/')}/admin/users/{user_id}/profile",
            headers={"X-Service-Key": settings.user_service_api_key},
            timeout=_LOOKUP_TIMEOUT_SECONDS,
        )
        if resp.status_code == 200:
            body = resp.json()
            profile = body if isinstance(body, dict) else None
        else:
            logger.warning(
                "user profile lookup for %s: HTTP %s", user_id, resp.status_code
            )
    except Exception as exc:  # noqa: BLE001 — identity is best-effort
        logger.warning("user profile lookup for %s failed: %s", user_id, exc)
    ttl = PROFILE_CACHE_SECONDS if profile is not None else PROFILE_FAILURE_CACHE_SECONDS
    with _lock:
        _cache[user_id] = (now + ttl, profile)
    return profile


def render_identity_line(user_id: str, profile: dict | None) -> str:
    """The system-prompt line naming the current user."""
    tail = " (the authenticated user talking to you)."
    if not profile:
        return f"Current user: {user_id}{tail}"
    parts: list[str] = []
    email = _clean(profile.get("contact_email"), 255)
    if email:
        parts.append(f"email: {email}")
    role = _clean(profile.get("role"), 32)
    if role:
        parts.append(f"role: {role}")
    open_ids = [
        _clean(i.get("external_id"), 255)
        for i in profile.get("identities") or []
        if isinstance(i, dict)
        and i.get("provider") == "lark"
        and not str(i.get("external_id") or "").startswith("union:")
    ]
    if open_ids:
        parts.append("Lark open_id: " + ", ".join(o for o in open_ids if o))
    parts.append(f"user_id: {user_id}")
    name = _clean(profile.get("display_name"))
    head = name or "name unknown"
    return f"Current user: {head} ({'; '.join(parts)}){tail}"


def identity_line(user_id: str) -> str:
    """Identity line for ``user_id`` — never raises."""
    try:
        return render_identity_line(user_id, fetch_user_profile(user_id))
    except Exception as exc:  # noqa: BLE001
        logger.warning("identity line for %s failed: %s", user_id, exc)
        return render_identity_line(user_id, None)
