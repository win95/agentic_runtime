"""LLM cost accounting + cost caps (group 1, 2026-12-10).

Cost, not tokens, is the real constraint. This module prices every
metered model call from its usage_metadata and enforces three caps:
per execution (the run budget: one pool for the main agent and its
subagents), per mission per day, and a daily account breaker.

Amounts are fractional USD cents: one Haiku call costs far less than a
cent, so rounding per call would record nothing.

Pricing notes: the table holds BASE rates (<=100k prompt tokens); past
100k the tier multiplier applies to the whole call. Cache reads and
writes are priced at their own multiples of the input rate. A model
missing from the table has no USD price: its tokens are bounded by
``cost_cap_execution_unpriced_tokens`` per run instead.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache

logger = logging.getLogger(__name__)

# USD per 1M tokens, base tier (<=100k prompt tokens).
DEFAULT_COST_TABLE: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input_usd_per_mtok": 0.10, "output_usd_per_mtok": 0.50},
}

# Anthropic long-context tier: prompts above this many input tokens
# are charged at LONG_CONTEXT_TIER_MULTIPLIER x the base rates.
LONG_CONTEXT_TIER_INPUT_TOKENS = 100_000
LONG_CONTEXT_TIER_MULTIPLIER = 5.0

# Anthropic prompt cache, as multiples of the input rate.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25

# A run's spend outlives its process: an INTERRUPTED run may resume days
# later in another worker.
_RUN_TTL_SECONDS = 7 * 24 * 3600

# Process-local ledger entries older than this are pruned on access.
_LEDGER_TTL_SECONDS = 2 * 3600


def cost_table() -> dict[str, dict[str, float]]:
    """Price table: built-in defaults + LLM_COST_TABLE_JSON overrides."""
    table = {model: dict(rates) for model, rates in DEFAULT_COST_TABLE.items()}
    try:
        from infra.config import settings

        raw = (getattr(settings, "llm_cost_table_json", "") or "").strip()
        if not raw:
            return table
        extra = json.loads(raw)
        if isinstance(extra, dict):
            for model, rates in extra.items():
                if isinstance(rates, dict):
                    table[str(model)] = {
                        "input_usd_per_mtok": float(
                            rates.get("input_usd_per_mtok") or 0
                        ),
                        "output_usd_per_mtok": float(
                            rates.get("output_usd_per_mtok") or 0
                        ),
                    }
    except Exception:  # noqa: BLE001 — bad table JSON: defaults only
        logger.warning("LLM_COST_TABLE_JSON unreadable; using defaults")
    return table


def model_rates(model: str) -> dict[str, float] | None:
    """Base rates of a model, or None when it has no price.

    Provider ids wrap the model name ("us.anthropic.claude-haiku-5-5-...").
    """
    table = cost_table()
    name = (model or "").strip()
    if name in table:
        return table[name]
    matches = [key for key in table if key and key in name]
    return table[max(matches, key=len)] if matches else None


def cost_usd_cents(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """USD cents of one model call (0 for a model with no price).

    ``input_tokens`` includes the cached part, as in usage_metadata.
    """
    rates = model_rates(model)
    if not rates:
        return 0.0
    tier = (
        LONG_CONTEXT_TIER_MULTIPLIER
        if input_tokens > LONG_CONTEXT_TIER_INPUT_TOKENS
        else 1.0
    )
    plain = max(0, input_tokens - cache_read_tokens - cache_write_tokens)
    billed_input = (
        plain
        + cache_read_tokens * CACHE_READ_MULTIPLIER
        + cache_write_tokens * CACHE_WRITE_MULTIPLIER
    )
    usd = (
        billed_input * rates["input_usd_per_mtok"]
        + output_tokens * rates["output_usd_per_mtok"]
    ) * tier / 1_000_000
    return usd * 100


@lru_cache(maxsize=1)
def _redis():
    """Broker Redis with short timeouts: it is written on every model call."""
    import redis

    from infra.config import settings

    return redis.Redis.from_url(
        settings.celery_broker_url,
        decode_responses=True,
        socket_timeout=1,
        socket_connect_timeout=1,
    )


def _run_key(execution_id: str) -> str:
    return f"llm:run_cost:{execution_id}"


class CostLedger:
    """What each run has spent: in this process, mirrored to Redis."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        self._unpriced_warned: set[str] = set()

    def _entry_locked(self, execution_id: str) -> dict:
        now = time.time()
        for key in [
            key
            for key, entry in self._entries.items()
            if now - entry["last_seen"] > _LEDGER_TTL_SECONDS
        ]:
            del self._entries[key]
        entry = self._entries.setdefault(execution_id, {"cents": 0.0, "unpriced_tokens": 0})
        entry["last_seen"] = now
        return entry

    def open(self, execution_id: str) -> None:
        """Load what an earlier part of this run (before a pause) spent."""
        if not execution_id:
            return
        try:
            stored = _redis().hgetall(_run_key(execution_id))
        except Exception as exc:  # noqa: BLE001 — Redis down: fail open
            logger.warning("Cost read failed open for execution %s: %s", execution_id, exc)
            return
        with self._lock:
            entry = self._entry_locked(execution_id)
            entry["cents"] = max(entry["cents"], float(stored.get("cents") or 0))
            entry["unpriced_tokens"] = max(
                entry["unpriced_tokens"], int(stored.get("unpriced_tokens") or 0)
            )

    def add(
        self,
        execution_id: str,
        mission_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Charge one model call to the run and the daily counters; return cents."""
        if not execution_id:
            return 0.0
        cents = cost_usd_cents(
            model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
        )
        unpriced = 0
        if model_rates(model) is None:
            unpriced = max(0, input_tokens - cache_read_tokens) + output_tokens
        with self._lock:
            entry = self._entry_locked(execution_id)
            entry["cents"] += cents
            entry["unpriced_tokens"] += unpriced
            warn = unpriced > 0 and model not in self._unpriced_warned
            if warn:
                self._unpriced_warned.add(model)
        if warn:
            logger.warning(
                "Model %r has no price (LLM_COST_TABLE_JSON): its runs are "
                "bounded by tokens and missing from the daily cost",
                model,
            )
        _store_call(execution_id, mission_id, cents, unpriced)
        return cents

    def total_cents(self, execution_id: str) -> float:
        """USD cents this execution has spent so far (0 when unknown)."""
        with self._lock:
            entry = self._entries.get(execution_id)
            return entry["cents"] if entry else 0.0

    def budget_used(self, execution_id: str, scale: float = 1.0) -> float:
        """Share of the run budget spent: 1.0 = exhausted, 0 = none or no cap."""
        with self._lock:
            entry = self._entries.get(execution_id)
            cents, unpriced = (entry["cents"], entry["unpriced_tokens"]) if entry else (0.0, 0)
        cap_cents, cap_tokens = execution_cost_cap_cents(), unpriced_token_cap()
        used = cents / cap_cents if cap_cents else 0.0
        used += unpriced / cap_tokens if cap_tokens else 0.0
        return used / scale

    def budget_text(self, execution_id: str, scale: float = 1.0) -> str:
        """The run's spend against its cap, for messages."""
        with self._lock:
            entry = self._entries.get(execution_id)
            cents, unpriced = (entry["cents"], entry["unpriced_tokens"]) if entry else (0.0, 0)
        parts = []
        if cents or not unpriced:
            parts.append(f"${cents / 100:.2f} of ${execution_cost_cap_cents() * scale / 100:.2f}")
        if unpriced:
            parts.append(f"{unpriced} of {int(unpriced_token_cap() * scale)} model tokens")
        return " + ".join(parts)


LEDGER = CostLedger()


def _cap_cents(name: str, default_usd: float) -> float:
    """One USD cap setting in cents (0 = off)."""
    from infra.config import settings

    return max(0.0, float(getattr(settings, name, default_usd))) * 100


def execution_cost_cap_cents() -> float:
    """Per-execution USD cap in cents (0 = off)."""
    return _cap_cents("cost_cap_execution_usd", 0.50)


def unpriced_token_cap() -> int:
    """Per-execution token cap for models with no USD price (0 = off)."""
    from infra.config import settings

    return max(0, int(getattr(settings, "cost_cap_execution_unpriced_tokens", 300_000)))


def degraded_worker_budget_ratio() -> float:
    """Run-budget multiplier for degraded interactive runs."""
    try:
        from infra.config import settings

        ratio = float(
            getattr(settings, "cost_cap_degraded_worker_budget_ratio", 0.5) or 0.5
        )
        return min(1.0, max(0.0, ratio))
    except Exception:  # noqa: BLE001 — config unreadable: half budget
        return 0.5


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _mission_day_key(mission_id: str) -> str:
    return f"llm:cost:mission:{mission_id}:{_today_utc()}"


def _account_day_key() -> str:
    return f"llm:cost:account:{_today_utc()}"


def _expire_at_utc_midnight(client, key: str) -> None:
    """Expire a daily counter at UTC midnight (reset each write)."""
    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    client.expire(key, int((midnight - now).total_seconds()))


def _store_call(execution_id: str, mission_id: str, cents: float, unpriced: int) -> None:
    """Add one call to the run's and the day's Redis counters (fail open)."""
    if not cents and not unpriced:
        return
    try:
        client = _redis()
        pipe = client.pipeline(transaction=False)
        run_key = _run_key(execution_id)
        if unpriced:
            pipe.hincrby(run_key, "unpriced_tokens", unpriced)
        if cents:
            pipe.hincrbyfloat(run_key, "cents", cents)
            for key in (_mission_day_key(mission_id), _account_day_key()):
                pipe.incrbyfloat(key, cents)
                _expire_at_utc_midnight(pipe, key)
        pipe.expire(run_key, _RUN_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost record failed open for execution %s: %s", execution_id, exc)


def daily_cost_cents(mission_id: str) -> float:
    """USD cents this mission spent today (0 when Redis is down)."""
    if not mission_id:
        return 0
    try:
        return float(_redis().get(_mission_day_key(mission_id)) or 0)
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost read failed open for mission %s: %s", mission_id, exc)
        return 0


def account_daily_cost_cents() -> float:
    """USD cents all missions spent today (0 when Redis is down)."""
    try:
        return float(_redis().get(_account_day_key()) or 0)
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost read failed open for account: %s", exc)
        return 0


def cost_caps_allow_dispatch(mission_id: str) -> tuple[bool, str]:
    """Whether an active mission round or a chat turn may start (daily caps)."""
    mission_day_cap = _cap_cents("cost_cap_mission_day_usd", 5.0)
    account_day_cap = _cap_cents("cost_cap_account_day_usd", 20.0)
    spent = daily_cost_cents(mission_id)
    if mission_day_cap and spent >= mission_day_cap:
        return False, (
            f"mission daily cost cap reached "
            f"(${spent / 100:.2f}/${mission_day_cap / 100:.2f})"
        )
    account_spent = account_daily_cost_cents()
    if account_day_cap and account_spent >= account_day_cap:
        return False, (
            f"account daily cost breaker tripped "
            f"(${account_spent / 100:.2f}/${account_day_cap / 100:.2f})"
        )
    return True, ""


def cost_degraded(mission_id: str) -> bool:
    """Whether interactive runs of this mission run degraded."""
    allowed, _ = cost_caps_allow_dispatch(mission_id)
    return not allowed
