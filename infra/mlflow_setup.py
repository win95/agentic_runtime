"""MLflow setup — primary observability: tracing for LangGraph/Deep Agents."""

from __future__ import annotations

import logging
import os
import time

from infra.config import settings

logger = logging.getLogger(__name__)

_setup_attempted = False
_tracing_enabled = False
_last_failure_at: float | None = None

# Minimum seconds between setup retries after a failed attempt.
RETRY_COOLDOWN_SECONDS = 60.0


def _apply_fail_fast_http_defaults() -> None:
    """Bound MLflow HTTP retries so a dead server fails fast, not after minutes."""

    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")


def setup_mlflow_tracing() -> bool:
    """Enable MLflow tracing for this process. Returns True if enabled."""
    global _setup_attempted, _tracing_enabled, _last_failure_at
    if _setup_attempted:
        if _tracing_enabled or _last_failure_at is None:
            return _tracing_enabled
        if time.monotonic() - _last_failure_at < RETRY_COOLDOWN_SECONDS:
            return False
    _setup_attempted = True
    _last_failure_at = None
    if not settings.mlflow_tracing_enabled:
        logger.info("MLflow tracing disabled (MLFLOW_TRACING_ENABLED=false).")
        return False
    _apply_fail_fast_http_defaults()
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment)
        import mlflow.langchain

        # run_tracer_inline=True: traces async graph runs too (the
        # langgraph dev server runs graphs with ainvoke()).
        mlflow.langchain.autolog(log_traces=True, run_tracer_inline=True)
    except Exception as exc:  # noqa: BLE001 — tracing must never break the app
        _last_failure_at = time.monotonic()
        logger.warning(
            "MLflow tracing unavailable (%s); continuing without tracing. "
            "Check MLFLOW_TRACKING_URI=%s and that the MLflow 3.x server is up.",
            exc,
            settings.mlflow_tracking_uri,
        )
        return False
    _tracing_enabled = True
    logger.info(
        "MLflow tracing enabled (uri=%s, experiment=%s)",
        settings.mlflow_tracking_uri,
        settings.mlflow_experiment,
    )
    return True


def is_mlflow_tracing_enabled() -> bool:
    """True when MLflow tracing was successfully enabled in this process."""
    return _tracing_enabled


def reset_mlflow_setup_for_tests() -> None:
    """Reset the once-only guard (tests only)."""
    global _setup_attempted, _tracing_enabled, _last_failure_at
    _setup_attempted = False
    _tracing_enabled = False
    _last_failure_at = None
