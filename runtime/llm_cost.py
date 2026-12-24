"""LLM cost accounting + cost caps (group 1, 2026-12-10).

Cost, not tokens, is the real constraint: a run can burn 30M tokens
without the system knowing what it spent until the bill arrives.
This module prices metered model calls (USD, from usage_metadata)
and enforces three caps — per execution, per mission per day, and a
daily account breaker — alongside the worker token budget.

Pricing notes: the table holds BASE rates (<=100k prompt tokens).
Anthropic charges 5x above 100k prompt tokens, so the tier
multiplier below applies 5x to the whole call once input exceeds
100k — deliberately conservative for a budget cap (it may
overstate, never understate, a long-context call). Cache reads are
priced at the full input rate (they really cost ~10% of input):
again conservative, in the cap's favour. A model missing from the
table costs $0 here — its spend is governed by the neuron quota
(group 5), not by USD; today that is every non-Anthropic model
(Cloudflare/LiteLLM calls are neurons, not dollars).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# USD per 1M tokens, base tier (<=100k prompt tokens).
DEFAULT_COST_TABLE: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input_usd_per_mtok": 0.10, "output_usd_per_mtok": 0.50},
}

# Anthropic long-context tier: prompts above this many input tokens
# are charged at LONG_CONTEXT_TIER_MULTIPLIER x the base rates.
LONG_CONTEXT_TIER_INPUT_TOKENS = 100_000
LONG_CONTEXT_TIER_MULTIPLIER = 5.0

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


def cost_usd_cents(model: str, input_tokens: int, output_tokens: int) -> int:
    """USD cents of one model call (0 for a model with no price)."""
    rates = cost_table().get((model or "").strip())
    if not rates:
        return 0
    in_rate = float(rates.get("input_usd_per_mtok") or 0)
    out_rate = float(rates.get("output_usd_per_mtok") or 0)
    tier = (
        LONG_CONTEXT_TIER_MULTIPLIER
        if int(input_tokens or 0) > LONG_CONTEXT_TIER_INPUT_TOKENS
        else 1.0
    )
    usd = (int(input_tokens or 0) * in_rate + int(output_tokens or 0) * out_rate) * tier / 1_000_000
    return max(0, int(round(usd * 100)))


class CostLedger:
    """Process-local cost ledger, keyed by execution_id (one run)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}

    def _prune_locked(self, now: float) -> None:
        stale = [
            key
            for key, entry in self._entries.items()
            if now - float(entry.get("last_seen") or 0) > _LEDGER_TTL_SECONDS
        ]
        for key in stale:
            self._entries.pop(key, None)

    def add(
        self, execution_id: str, model: str, input_tokens: int, output_tokens: int
    ) -> int:
        """Charge one model call; return the cents it cost."""
        if not execution_id:
            return 0
        cents = cost_usd_cents(model, input_tokens, output_tokens)
        with self._lock:
            now = time.time()
            self._prune_locked(now)
            entry = self._entries.setdefault(
                execution_id,
                {
                    "cents": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "model_calls": 0,
                    "flushed": False,
                    "last_seen": now,
                },
            )
            entry["cents"] += cents
            entry["input_tokens"] += int(input_tokens or 0)
            entry["output_tokens"] += int(output_tokens or 0)
            entry["model_calls"] += 1
            entry["last_seen"] = now
        return cents

    def total_cents(self, execution_id: str) -> int:
        """USD cents this execution has spent so far (0 when unknown)."""
        if not execution_id:
            return 0
        with self._lock:
            entry = self._entries.get(execution_id)
            return int(entry["cents"]) if entry else 0

    def is_flushed(self, execution_id: str) -> bool:
        """Whether this execution's cost was already flushed to Redis."""
        if not execution_id:
            return True
        with self._lock:
            entry = self._entries.get(execution_id)
            return bool(entry and entry.get("flushed"))

    def mark_flushed(self, execution_id: str) -> None:
        """Mark this execution's cost as flushed to Redis."""
        if not execution_id:
            return
        with self._lock:
            entry = self._entries.get(execution_id)
            if entry is not None:
                entry["flushed"] = True


LEDGER = CostLedger()


def _cost_caps() -> tuple[int, int, int]:
    """(execution, mission-day, account-day) caps in USD cents."""
    try:
        from infra.config import settings

        execution = float(getattr(settings, "cost_cap_execution_usd", 0.50) or 0.50)
        mission_day = float(getattr(settings, "cost_cap_mission_day_usd", 5.0) or 5.0)
        account_day = float(getattr(settings, "cost_cap_account_day_usd", 20.0) or 20.0)
        return (
            max(0, int(round(execution * 100))),
            max(0, int(round(mission_day * 100))),
            max(0, int(round(account_day * 100))),
        )
    except Exception:  # noqa: BLE001 — config unreadable: safe defaults
        return (50, 500, 2000)


def execution_cost_cap_cents() -> int:
    """Per-execution USD cap in cents (0 = off)."""
    return _cost_caps()[0]


def degraded_worker_budget_ratio() -> float:
    """Worker-budget multiplier for degraded interactive runs."""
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


def record_execution_cost(mission_id: str, cents: int) -> None:
    """Add one execution's cost to the daily counters (fail open)."""
    if not mission_id or not cents:
        return
    try:
        from runtime.router.pending import broker_redis

        client = broker_redis()
        mission_key = _mission_day_key(mission_id)
        account_key = _account_day_key()
        client.incrby(mission_key, int(cents))
        client.incrby(account_key, int(cents))
        _expire_at_utc_midnight(client, mission_key)
        _expire_at_utc_midnight(client, account_key)
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost record failed open for mission %s: %s", mission_id, exc)


def daily_cost_cents(mission_id: str) -> int:
    """USD cents this mission spent today (0 when Redis is down)."""
    if not mission_id:
        return 0
    try:
        from runtime.router.pending import broker_redis

        return int(broker_redis().get(_mission_day_key(mission_id)) or 0)
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost read failed open for mission %s: %s", mission_id, exc)
        return 0


def account_daily_cost_cents() -> int:
    """USD cents all missions spent today (0 when Redis is down)."""
    try:
        from runtime.router.pending import broker_redis

        return int(broker_redis().get(_account_day_key()) or 0)
    except Exception as exc:  # noqa: BLE001 — Redis down: fail open
        logger.warning("Cost read failed open for account: %s", exc)
        return 0


def cost_caps_allow_dispatch(mission_id: str) -> tuple[bool, str]:
    """Whether a scheduled/active dispatch may run (daily caps)."""
    _, mission_day_cap, account_day_cap = _cost_caps()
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
