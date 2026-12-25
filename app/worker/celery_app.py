"""Celery application — Execution Dispatcher (Layer 2)."""

from __future__ import annotations

from celery import Celery
from celery.signals import worker_init

from app.runtime_ports import install_runtime_ports
from infra.config import settings
from infra.langsmith_setup import setup_langsmith
from infra.mlflow_setup import setup_mlflow_tracing

setup_langsmith()
setup_mlflow_tracing()
# The worker runs the mission graph: hand the runtime its platform
# services (runtime/ports.py).
install_runtime_ports()

celery_app = Celery(
    "agentic_runtime",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.worker.tasks"],
)

_visibility = settings.resolved_celery_visibility_timeout
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_time_limit=settings.execution_timeout_seconds + 300,
    task_soft_time_limit=settings.execution_timeout_seconds,
    result_expires=86400,
    broker_transport_options={"visibility_timeout": _visibility},
    redis_backend_transport_options={"visibility_timeout": _visibility},
    # Beat: every 60s dispatch executions for due schedules (see
    # app.worker.tasks.run_due_schedules). The schedule lives in code;
    # beat's local state file only remembers last-run times, and losing
    # it is harmless — due checks live in PostgreSQL.
    beat_schedule={
        "run-due-schedules-every-minute": {
            "task": "app.worker.tasks.run_due_schedules",
            "schedule": 60.0,
        },
        # Sandbox reap (docs/sandbox.md): destroy sandboxes idle
        # longer than the TTL, so dead sessions stop leaking
        # containers. Reap failures stay active for the next run.
        "sandbox-reap-idle": {
            "task": "app.worker.tasks.reap_idle_sandboxes",
            "schedule": float(settings.sandbox_idle_ttl_seconds),
        },
        "reap-stale-executions": {
            "task": "app.worker.tasks.reap_stale_executions",
            "schedule": 300.0,
        },
        # Active mission runtimes (phase 5, F9+F10/F12): one logical
        # tick per active runtime — a round when it has open todos,
        # a setup refresh when its list is empty and the rest is over,
        # nothing otherwise. The sweep is the loop; no `while True`
        # lives in any task.
        "tick-active-mission-runtimes": {
            "task": "app.worker.tasks.tick_active_runtimes",
            "schedule": float(settings.mission_runtime_active_tick_minutes) * 60.0,
        },
    },
)


@worker_init.connect
def _config_drift_check(**_kwargs) -> None:
    """Startup config-drift check, once per worker (main process, before"""
    from runtime.tools.mcp_config_check import (
        ConfigDriftError,
        run_startup_config_check,
    )

    try:
        run_startup_config_check("worker")
    except ConfigDriftError as exc:
        raise SystemExit(1) from exc


@worker_init.connect
def _setup_checkpointer(**_kwargs) -> None:
    """Create the checkpoint tables once, before the worker forks.

    Otherwise the pool processes race to create them on their first
    runs against a new database, and the losers run without a
    checkpointer. Best-effort: get_checkpointer logs a failure and the
    first run tries again.
    """
    if not settings.checkpoint_enabled:
        return
    from runtime.mission_graph import get_checkpointer

    with get_checkpointer():
        pass
