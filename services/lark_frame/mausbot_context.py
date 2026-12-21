"""Identity lookup + conversation history for the OpenMausBot forward path.

Both layers are enrich-only and fail-open (tran 2026-12-16): an external
service dying must never stop the core bot — identity/history just go
empty. Blocking exists only behind the LARK_USER_GATE flag and only on a
verified unknown/disabled answer from user_service.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Bot that the identity gate protects when LARK_USER_GATE is on; the
# legacy spaced name is accepted during the rename transition.
CRM_BOT_NAMES = frozenset({"Agent_CRM", "Agent CRM"})

IDENTITY_CACHE_SECONDS = 3600.0
IDENTITY_NEGATIVE_CACHE_SECONDS = 60.0
IDENTITY_ERROR_CACHE_SECONDS = 10.0
PERMISSION_CACHE_SECONDS = 300.0


@dataclass
class IdentityResult:
    outcome: str  # resolved|unknown|disabled|unauthorized|error|skipped
    identity: dict | None = None


class IdentityResolver:
    """Service call: user_service by-identity lookup, cached, fail-open."""

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 2.0,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.timeout = timeout
        self._cache: dict[str, tuple[float, IdentityResult]] = {}
        self._lock = threading.Lock()

    def resolve(
        self, union_id: str = "", open_id: str = "", app_name: str = ""
    ) -> IdentityResult:
        """Service call: union identity first, then open_id; never raises."""
        if not self.base_url or not self.api_key:
            return IdentityResult("skipped")
        external_ids = []
        if union_id:
            external_ids.append(f"union:{union_id}")
        if open_id:
            external_ids.append(open_id)
        if not external_ids:
            return IdentityResult("skipped")
        # open_id differs per Lark app, so the cache is namespaced by
        # entry app: one app's result never serves the other app.
        cache_key = f"{app_name}|" + "|".join(external_ids)
        now = time.time()
        with self._lock:
            hit = self._cache.get(cache_key)
            if hit is not None and hit[0] > now:
                return hit[1]
        result = IdentityResult("unknown")
        for external_id in external_ids:
            result = self._lookup(external_id)
            if result.outcome != "unknown":
                break
        ttl = {
            "resolved": IDENTITY_CACHE_SECONDS,
            "disabled": IDENTITY_CACHE_SECONDS,
            "unknown": IDENTITY_NEGATIVE_CACHE_SECONDS,
        }.get(result.outcome, IDENTITY_ERROR_CACHE_SECONDS)
        with self._lock:
            self._cache[cache_key] = (now + ttl, result)
        return result

    def _lookup(self, external_id: str) -> IdentityResult:
        """Service call: one by-identity GET; every failure is an outcome."""
        query = urllib.parse.urlencode(
            {"provider": "lark", "external_id": external_id}
        )
        request = urllib.request.Request(
            f"{self.base_url}/admin/users/by-identity?{query}",
            headers={"X-Service-Key": self.api_key},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return IdentityResult("unknown")
            if exc.code == 403:
                return IdentityResult("disabled")
            if exc.code == 401:
                return IdentityResult("unauthorized")
            return IdentityResult("error")
        except Exception:  # noqa: BLE001 — fail-open: empty identity
            return IdentityResult("error")
        if not isinstance(data, dict) or not data.get("id"):
            return IdentityResult("error")
        identity = {
            "user_id": str(data.get("id") or ""),
            "display_name": str(data.get("display_name") or ""),
            "email": str(data.get("contact_email") or data.get("email") or ""),
            "role": str(data.get("role") or ""),
            "is_active": data.get("is_active", True),
            "permissions": [str(p) for p in data.get("permissions") or []],
        }
        if identity["is_active"] is False:
            return IdentityResult("disabled", identity)
        return IdentityResult("resolved", identity)

    def provision(
        self,
        *,
        union_id: str = "",
        open_id: str = "",
        email: str = "",
        display_name: str = "",
        app_name: str = "",
    ) -> IdentityResult:
        """Service call: create (or link) the user for a Lark sender.

        Used when a sender is unknown: email comes from the Lark contact
        directory. union_id is linked when present (same across Lark
        apps), else this app's open_id. Never raises; failures return an
        error outcome and the message carries on without identity.
        """
        if not self.base_url or not self.api_key or not email:
            return IdentityResult("skipped")
        external_id = f"union:{union_id}" if union_id else open_id
        if not external_id:
            return IdentityResult("skipped")
        try:
            user = self._post(
                "/admin/users",
                {"email": email, "provider": "lark", "external_id": external_id},
                method="POST",
            )
            if display_name or email:
                user = self._post(
                    f"/admin/users/{urllib.parse.quote(str(user['id']))}/profile",
                    {"display_name": display_name or None, "contact_email": email},
                    method="PATCH",
                ) or user
        except urllib.error.HTTPError as exc:
            return IdentityResult("disabled" if exc.code == 403 else "error")
        except Exception:  # noqa: BLE001 — fail-open
            return IdentityResult("error")
        identity = {
            "user_id": str(user.get("id") or ""),
            "display_name": str(user.get("display_name") or display_name or ""),
            "email": str(user.get("contact_email") or user.get("email") or email),
            "role": str(user.get("role") or ""),
            "is_active": user.get("is_active", True),
        }
        result = IdentityResult(
            "disabled" if identity["is_active"] is False else "resolved", identity
        )
        # Drop cached "unknown" answers so the next lookup sees the user.
        with self._lock:
            for key in [k for k in self._cache if k.startswith(f"{app_name}|")]:
                if (union_id and f"union:{union_id}" in key) or (open_id and open_id in key):
                    self._cache.pop(key, None)
        return result

    def _post(self, path: str, body: dict, *, method: str) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            method=method,
            headers={"X-Service-Key": self.api_key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8") or "{}")


def identity_block(identity: dict | None) -> str:
    """Service call: one-line identity note for the instruction, or empty."""
    if not identity:
        return ""
    name = identity.get("display_name") or ""
    email = identity.get("email") or ""
    role = identity.get("role") or ""
    who = name or identity.get("user_id") or ""
    if not who:
        return ""
    parts = [f"Người dùng hiện tại: {who}"]
    if email and email != who:
        parts.append(f"({email})")
    if role:
        parts.append(f"vai trò {role}")
    perms = [p for p in identity.get("permissions") or [] if p]
    if perms:
        parts.append(f"quyền bot: {', '.join(perms)}")
    return " ".join(parts) + "."


class HistoryStore:
    """Service call: per bot+session turns in Redis, empty on any failure."""

    def __init__(
        self,
        redis_url: str | None = None,
        max_chars: int = 7000,
        ttl_seconds: int = 86400,
        client=None,
    ):
        self.max_chars = max(0, int(max_chars))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self._redis = client
        if self._redis is None and redis_url:
            try:
                import redis as redis_lib

                self._redis = redis_lib.Redis.from_url(
                    redis_url, socket_connect_timeout=2, socket_timeout=2
                )
                self._redis.ping()
            except Exception as exc:  # noqa: BLE001 — history is optional
                self._redis = None
                logger.warning("HistoryStore: Redis unreachable (%s)", exc)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @staticmethod
    def _key(bot: str, session_id: str) -> str:
        return f"lark:history:{bot}:{session_id}"

    @contextmanager
    def lock(self, bot: str, session_id: str):
        """Service call: serialize one bot+session turn end to end."""
        key = self._key(bot, session_id)
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            yield

    def load_block(self, bot: str, session_id: str) -> str:
        """Service call: recent turns under the char cap, oldest dropped."""
        if self._redis is None or self.max_chars <= 0:
            return ""
        try:
            raw_turns = self._redis.lrange(self._key(bot, session_id), 0, -1)
        except Exception:  # noqa: BLE001 — fail-open: empty history
            return ""
        turns = []
        for raw in raw_turns or []:
            try:
                turn = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            except Exception:  # noqa: BLE001 — skip corrupt entries
                continue
            if isinstance(turn, dict) and turn.get("reply"):
                turns.append(turn)
        return self._render(turns)

    def _render(self, turns: list[dict]) -> str:
        header = "Lịch sử hội thoại gần đây:"
        budget = self.max_chars - len(header) - 1
        if budget <= 0:
            return ""
        picked: list[str] = []
        used = 0
        for turn in reversed(turns):
            sender = str(turn.get("sender") or "Người dùng")
            text = str(turn.get("text") or "")
            reply = str(turn.get("reply") or "")
            rendered = f"{sender}: {text}\nBot: {reply}"
            cost = len(rendered) + 1
            if used + cost > budget:
                if not picked:
                    picked.append(rendered[:budget])
                break
            picked.append(rendered)
            used += cost
        if not picked:
            return ""
        return header + "\n" + "\n".join(reversed(picked))

    def store(
        self, bot: str, session_id: str, *, sender: str, text: str, reply: str
    ) -> None:
        """Service call: append one completed turn, sliding TTL."""
        if self._redis is None or not reply:
            return
        entry = json.dumps(
            {"sender": sender, "text": text, "reply": reply}, ensure_ascii=False
        )
        try:
            pipe = self._redis.pipeline()
            pipe.rpush(self._key(bot, session_id), entry)
            pipe.ltrim(self._key(bot, session_id), -100, -1)
            if self.ttl_seconds > 0:
                pipe.expire(self._key(bot, session_id), self.ttl_seconds)
            pipe.execute()
        except Exception:  # noqa: BLE001 — fail-open: store skipped
            pass

    def clear(self, bot: str, session_id: str) -> None:
        """Service call: drop one bot+session history (reset keyword)."""
        if self._redis is None:
            return
        try:
            self._redis.delete(self._key(bot, session_id))
        except Exception:  # noqa: BLE001 — fail-open
            pass


class PermissionDirectory:
    """Service call: who holds each bot permission, from user_service.

    Cached PERMISSION_CACHE_SECONDS; on any failure the last good answer
    is kept (or empty), so callers fall back to their env lists.
    """

    def __init__(self, base_url: str = "", api_key: str = "", timeout: float = 3.0):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.timeout = timeout
        self._data: dict[str, list[str]] = {}
        self._at = 0.0
        self._lock = threading.Lock()

    def emails(self, permission: str) -> list[str]:
        if not self.base_url or not self.api_key:
            return []
        now = time.time()
        with self._lock:
            fresh = now - self._at < PERMISSION_CACHE_SECONDS
            if fresh:
                return list(self._data.get(permission, []))
        try:
            request = urllib.request.Request(
                f"{self.base_url}/admin/permissions",
                headers={"X-Service-Key": self.api_key},
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            data = {
                p.get("name"): [u.get("email", "").lower() for u in p.get("users") or [] if u.get("email")]
                for p in body.get("permissions") or []
            }
            with self._lock:
                self._data, self._at = data, now
        except Exception as exc:  # noqa: BLE001 — keep last answer / env fallback
            logger.warning("PermissionDirectory: user_service unreachable (%s)", str(exc)[:120])
            with self._lock:
                self._at = now - PERMISSION_CACHE_SECONDS + IDENTITY_ERROR_CACHE_SECONDS
        with self._lock:
            return list(self._data.get(permission, []))


STAFF_CACHE_SECONDS = 600.0
STAFF_ERROR_RETRY_SECONDS = 60.0


class StaffDirectory:
    """Service call: who may use Agent_CRM = active rows of the CRM Staff table.

    Read in one ``crm_lookup(kind=staff)`` call on the awing-base MCP and
    cached STAFF_CACHE_SECONDS. ``is_member`` answers None when the table
    cannot be read (no URL, awing-base down): callers let the user through,
    since without awing-base the bot cannot read CRM data anyway.
    """

    def __init__(self, mcp_url: str = "", client_factory=None):
        self.mcp_url = mcp_url or ""
        self._factory = client_factory
        self._emails: set[str] = set()
        self._open_ids: set[str] = set()
        self._loaded = False
        self._at = 0.0
        self._lock = threading.Lock()

    def _client(self):
        if self._factory:
            return self._factory()
        from services.lark_frame.mcp_client import McpClient

        return McpClient(self.mcp_url, timeout=30.0)

    def refresh(self) -> bool:
        """Service call: reload the Staff table now. -> loaded?"""
        if not self.mcp_url and not self._factory:
            return False
        now = time.time()
        try:
            data = self._client().data("crm_lookup", {"kind": "staff"})
            items = data.get("items") or []
            emails = {str(i.get("email") or "").strip().lower() for i in items}
            open_ids = {str(i.get("open_id") or "").strip() for i in items}
            with self._lock:
                self._emails = {e for e in emails if e}
                self._open_ids = {o for o in open_ids if o}
                self._loaded, self._at = True, now
            return True
        except Exception as exc:  # noqa: BLE001 — fail-open, keep last answer
            logger.warning("StaffDirectory: awing-base unreachable (%s)", str(exc)[:160])
            with self._lock:
                # Retry soon, not on every message.
                self._at = now - STAFF_CACHE_SECONDS + STAFF_ERROR_RETRY_SECONDS
            return False

    def is_member(self, email: str = "", open_id: str = "") -> bool | None:
        """Service call: True/False, or None when Staff cannot be read."""
        with self._lock:
            stale = time.time() - self._at >= STAFF_CACHE_SECONDS
        if stale:
            self.refresh()
        with self._lock:
            if not self._loaded:
                return None
            e = (email or "").strip().lower()
            return bool((e and e in self._emails) or (open_id and open_id in self._open_ids))


def merge_emails(*groups) -> tuple:
    """Router call: unique lowercase emails, env lists first."""
    seen: list[str] = []
    for group in groups:
        for email in group or ():
            e = (email or "").strip().lower()
            if e and e not in seen:
                seen.append(e)
    return tuple(seen)
