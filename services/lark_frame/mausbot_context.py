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
        }
        if identity["is_active"] is False:
            return IdentityResult("disabled", identity)
        return IdentityResult("resolved", identity)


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
