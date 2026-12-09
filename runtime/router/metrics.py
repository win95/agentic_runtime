"""Router measurement (E3): structured log per call + in-memory aggregate.

Every router call is recorded once — latency, prompt-token estimate,
decision, fallback — as a structured ``router.metrics`` log line (the
durable part) and into process-local counters (the aggregate part:
decision rates + p95 latency). The counters are in-memory only: they
reset on restart and are NOT a dashboard. ``router_metrics_snapshot``
exposes them for a future ``GET /router/metrics`` or a probe script.
The flush task does not record (it re-invokes the graph for held
turns); only endpoint routes are counted, so one turn is counted once.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter, deque

logger = logging.getLogger(__name__)

# Bounded latency history for the p95 (per process, last 1000 calls).
_MAX_LATENCY_SAMPLES = 1000


class RouterMetrics:
    """Process-local router counters (not shared across workers)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = 0
        self.decisions: Counter = Counter()
        self.fallback_count = 0
        self.latencies_ms: deque = deque(maxlen=_MAX_LATENCY_SAMPLES)
        self.prompt_tokens_total = 0

    def record(
        self,
        *,
        decision: str,
        latency_ms: float,
        prompt_tokens_est: int = 0,
        fallback: str | None = None,
        mission_source: str | None = None,
        mission_resolved: bool | None = None,
    ) -> dict:
        """Record one router call; returns the record (also logged)."""
        record = {
            "decision": decision,
            "latency_ms": round(float(latency_ms), 1),
            "prompt_tokens_est": int(prompt_tokens_est or 0),
            "fallback": fallback,
            "mission_source": mission_source,
            "mission_resolved": mission_resolved,
        }
        with self._lock:
            self.total += 1
            self.decisions[decision] += 1
            if fallback:
                self.fallback_count += 1
            self.latencies_ms.append(float(latency_ms))
            self.prompt_tokens_total += int(prompt_tokens_est or 0)
        logger.info(
            "router.metrics decision=%s latency_ms=%.1f "
            "prompt_tokens_est=%d fallback=%s mission_source=%s "
            "mission_resolved=%s",
            decision,
            float(latency_ms),
            int(prompt_tokens_est or 0),
            fallback or "-",
            mission_source or "-",
            mission_resolved,
        )
        return record

    def snapshot(self) -> dict:
        """Aggregate: decision rates + p95 latency (in-memory only)."""
        with self._lock:
            latencies = sorted(self.latencies_ms)
            total = self.total
            decisions = dict(self.decisions)
            fallback_count = self.fallback_count
            prompt_tokens_total = self.prompt_tokens_total
        p95 = None
        if latencies:
            idx = min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))
            p95 = round(latencies[idx], 1)
        return {
            "total": total,
            "decisions": decisions,
            "decision_rate": {
                name: (count / total if total else 0.0)
                for name, count in decisions.items()
            },
            "fallback_count": fallback_count,
            "fallback_rate": (fallback_count / total if total else 0.0),
            "p95_latency_ms": p95,
            "prompt_tokens_total_est": prompt_tokens_total,
        }

    def reset(self) -> None:
        """Clear all counters (tests)."""
        with self._lock:
            self.total = 0
            self.decisions.clear()
            self.fallback_count = 0
            self.latencies_ms.clear()
            self.prompt_tokens_total = 0


_METRICS = RouterMetrics()


def record_router_call(**kwargs) -> dict:
    """Record one router call on the process-global counters."""
    return _METRICS.record(**kwargs)


def router_metrics_snapshot() -> dict:
    """Current aggregate (see :class:`RouterMetrics`)."""
    return _METRICS.snapshot()


def reset_router_metrics() -> None:
    """Clear the process-global counters (tests)."""
    _METRICS.reset()
