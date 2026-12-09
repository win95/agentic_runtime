"""FastAPI application factory — Platform API entrypoint (Layer 1).

The API manages configuration and execution lifecycle. It never runs an
agent inline; execution runs in the Celery worker (Layer 2).

D5 documented exception: this module imports
``runtime.harness.registry`` (``harness_index_degraded``, in
``/health``) — the app -> runtime import is allowed (harness/mission
config lives in ``runtime/``). No NEW cross-boundary imports were
added in Phase 5b.

D5 (infra, Phase 6): this module also imports
``infra.langsmith_setup`` / ``infra.mlflow_setup`` (tracing bootstrap
in the lifespan). Allowed exception, not ported: ``infra/`` is the
process-level observability setup imported by every entrypoint (API
lifespan, Celery worker, langgraph dev server) and it itself imports
``app.config`` — moving it under ``app/`` or behind an interface
would touch every entrypoint for no behaviour change. No NEW
``infra`` imports were added in Phase 6.

The lifespan also imports ``runtime.tools.mcp_config_check`` (startup
config-drift check, lazy import) — same documented app -> runtime
exception: the check reads the runtime tool registry + skill maps.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.config import settings
from app.core.db import init_db
from app.routers import (
    agent_versions,
    agents,
    documents,
    executions,
    fast_router,
    guest,
    lark,
    mission_runtimes,
    missions,
    models,
    ontology,
    permissions,
    policies,
    results,
    schedules,
    sessions,
    threads,
    tools,
)
from app.schemas.misc import HealthResponse
from infra.langsmith_setup import setup_langsmith
from infra.mlflow_setup import setup_mlflow_tracing

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.database_url.startswith("sqlite"):
        try:
            init_db()
        except Exception as exc:  # DB down in dev — API still starts
            logger.warning("init_db failed (DB may be unavailable): %s", exc)
    if setup_langsmith():
        logger.info("LangSmith tracing enabled (project=%s)", settings.langsmith_project)
    else:
        logger.info("LangSmith tracing disabled.")
    if setup_mlflow_tracing():
        logger.info("MLflow tracing enabled (experiment=%s)", settings.mlflow_experiment)
    else:
        logger.info("MLflow tracing disabled.")
    # Config drift (MCP capability maps vs seeded skills/missions): one
    # warning at startup; raises only with CONFIG_DRIFT_STRICT=true.
    from runtime.tools.mcp_config_check import run_startup_config_check

    run_startup_config_check("api")
    # Mission catalog drift (phase 1, mission_runtime): one warning at
    # startup when a DB mission cannot be used by resolve_mission
    # (no objective / no agent). Advisory only, never raises.
    from runtime.router.mission_catalog import run_startup_mission_catalog_check

    run_startup_mission_catalog_check("api")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Agentic Runtime", version=__version__, lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        from runtime.harness.registry import harness_index_degraded

        degraded = harness_index_degraded()
        return HealthResponse(
            status="ok" if not degraded else "degraded",
            app=settings.app_name,
            version=__version__,
            environment=settings.environment,
            harness_index_degraded=degraded,
        )

    app.include_router(missions.router)
    app.include_router(mission_runtimes.router)
    app.include_router(agents.router)
    app.include_router(agent_versions.router)
    app.include_router(tools.router)
    app.include_router(models.router)
    app.include_router(policies.router)
    app.include_router(executions.router)
    app.include_router(sessions.router)
    app.include_router(threads.threads_router)
    app.include_router(threads.runs_router)
    app.include_router(results.router)
    app.include_router(schedules.router)
    app.include_router(ontology.router)
    app.include_router(permissions.router)
    app.include_router(documents.router)
    app.include_router(guest.router)
    app.include_router(lark.router)
    app.include_router(fast_router.router)
    return app


app = create_app()
