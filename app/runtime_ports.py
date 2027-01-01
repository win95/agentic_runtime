"""Install the platform services the runtime calls (see runtime/ports.py).

Every process that runs the mission graph calls
:func:`install_runtime_ports` once at startup: the API (app.main), the
Celery worker (app.worker.celery_app), ``langgraph dev``
(app/graph_entry.py) and the scripts that run missions in-process.
Calling it again is harmless.
"""

from __future__ import annotations

from runtime import ports


def _schedule_router_flush(
    mission_id: str, session_id: str, user_id: str | None, countdown: int
) -> None:
    """Queue the router's held-turn flush on the default Celery queue."""
    from app.worker.tasks import flush_router_pending

    flush_router_pending.apply_async(
        args=[mission_id, session_id, user_id],
        countdown=countdown,
        queue="celery",
    )


def install_runtime_ports() -> None:
    """Hand the runtime the app's service modules and the flush task."""
    from app.services import (
        agent_version_service,
        execution_service,
        mission_runtime_service,
        mission_service,
        permission_service,
        sandbox_service,
        session_service,
    )

    ports.install(
        agent_versions=agent_version_service,
        executions=execution_service,
        missions=mission_service,
        mission_runtimes=mission_runtime_service,
        permissions=permission_service,
        sandboxes=sandbox_service,
        sessions=session_service,
        schedule_router_flush=_schedule_router_flush,
    )
