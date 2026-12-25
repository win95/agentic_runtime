"""Worker subagent (B3): compiled lazily, at most once per run."""

from __future__ import annotations

import logging

from runtime.agent_node.sandbox import begin_run_export_async, resolve_sandbox_backend_async
from runtime.agent_node.version import resolve_agent_version_async, version_model_config

logger = logging.getLogger(__name__)

# Capabilities the worker gets on top of the caller's: tavily
# (web_research), minio_upload_file (minio) and search_worker_documents
# from the rag MCP server (worker_rag).
WORKER_EXTRA_CAPABILITIES = ("web_research", "minio", "worker_rag")


class LazyWorkerSubagent:
    """Builds the worker on first ``resolve()`` and caches the outcome.

    The flow branch hands the holder to the subgraph, which resolves it
    only for a routed flow that lists ``task``; the free-form branch
    resolves it before building its agent. A failed build resolves to
    (None, ..., note) and the run proceeds without the worker.
    """

    def __init__(self, mission, state, context, hook_middleware, registry):
        self._args = (mission, state, context, hook_middleware, registry)
        self._resolved = False
        self.worker = None
        self.backend = None
        self.export_started_at = None
        self.note = None

    @property
    def built(self) -> bool:
        """True once a build was attempted (success or failure)."""
        return self._resolved

    @property
    def failed(self) -> bool:
        """True when a declared worker could not be built."""
        return self._resolved and self.worker is None and self.note is not None

    async def resolve(self):
        """Build once (or return the cached 4-tuple). Never raises."""
        if self._resolved:
            return self.worker, self.backend, self.export_started_at, self.note
        self._resolved = True
        try:
            outcome = await build_worker_subagent(*self._args)
            self.worker, self.backend, self.export_started_at, self.note = outcome
        except Exception as exc:  # noqa: BLE001 — worker never breaks a run
            logger.warning("Worker agent could not be built: %s", exc)
            self.worker = None
            self.backend = None
            self.export_started_at = None
            self.note = f"Worker could not be built ({exc}) — running without the worker."
        return self.worker, self.backend, self.export_started_at, self.note


def _bind_upload_tool(worker_tools, worker_backend, *, agent_id, session_id, execution_id):
    """Bind minio_upload_file to the worker backend (per run)."""
    try:
        from runtime.tools.minio_tools import bind_minio_upload_backend

        bound = []
        for tool in worker_tools:
            if getattr(tool, "name", None) == "minio_upload_file":
                tool = bind_minio_upload_backend(
                    tool,
                    worker_backend,
                    agent_id=agent_id,
                    session_id=session_id or None,
                    execution_id=execution_id,
                )
            bound.append(tool)
        return bound
    except Exception as exc:  # noqa: BLE001 — worker never breaks a run
        logger.warning("Could not bind minio_upload_file: %s", exc)
        return worker_tools


def _attach_auto_uploader(hook_middleware, worker_tools, worker_backend, started_at, meter):
    """Upload files the worker left behind when its ``task`` call returns."""
    try:
        from runtime.worker_upload import WorkerAutoUploader

        upload_tool = next(
            (t for t in worker_tools if getattr(t, "name", None) == "minio_upload_file"),
            None,
        )
        if upload_tool is not None:
            hook_middleware.worker_shared["auto_uploader"] = WorkerAutoUploader(
                upload_tool,
                worker_backend,
                run_started_at=started_at,
                meter=meter,
            )
    except Exception as exc:  # noqa: BLE001 — auto-upload never breaks a run
        logger.warning("Could not set up worker auto-upload: %s", exc)


async def build_worker_subagent(
    mission, state, context, hook_middleware, registry
):
    """Compile the declared worker subagent.

    Returns ``(worker, backend, export_started_at, note)``; ``worker``
    is None when the mission declares no worker or it cannot be built.
    """
    from runtime.deep_agent import (
        WORKER_RESPONSE_FORMAT,
        WORKER_SUBAGENT_DESCRIPTION,
        WORKER_SUBAGENT_NAME,
        build_deep_agent,
    )
    from runtime.hooks.middleware import HookMiddleware
    from runtime.mission_runtime import WorkerBudget

    subs = (mission.get("execution") or {}).get("subagents") or []
    decl = next((s for s in subs if isinstance(s, dict) and s.get("agent_id")), None)
    if decl is None:
        return None, None, None, None
    worker_agent_id = str(decl["agent_id"])
    worker_name = str(decl.get("name") or WORKER_SUBAGENT_NAME)
    session_id = state.get("session_id") or ""
    execution_id = state.get("execution_id") or ""

    # 1. The worker's pinned version (prompt / model / allowed_tools).
    # No active version means no worker: seed it with
    # `make seed-agent AGENT=<id>`.
    worker_version, _, _ = await resolve_agent_version_async(worker_agent_id)
    if worker_version is None:
        return (
            None,
            None,
            None,
            f"Worker '{worker_agent_id}' has no active AgentVersion — "
            f"run make seed-agent AGENT={worker_agent_id}.",
        )

    # 2. The worker's sandbox (same session as the caller). Without
    # one the worker runs on the in-memory backend, without `execute`.
    worker_backend = None
    worker_export_started_at: float | None = None
    if decl.get("sandbox") is True and session_id:
        worker_backend = await resolve_sandbox_backend_async(
            session_id=session_id,
            agent_id=worker_agent_id,
            mission_id=state.get("mission_id") or "",
            execution_config=mission.get("execution") or {},
            label="Worker sandbox backend",
        )
        if worker_backend is not None:
            worker_export_started_at = await begin_run_export_async(worker_backend)

    # 3. The worker's tools: the caller's capabilities plus the
    # worker-only ones, gated by the worker version's allowed_tools.
    worker_context = dict(context)
    worker_context["capabilities"] = list(
        dict.fromkeys([*(context.get("capabilities") or []), *WORKER_EXTRA_CAPABILITIES])
    )
    worker_context["allowed_tools"] = list(worker_version.allowed_tools or [])
    try:
        worker_tools = registry.get_langchain_tools(worker_context)
    except Exception as exc:  # noqa: BLE001 — worker never breaks a run
        logger.warning("Worker tools could not be built: %s", exc)
        return (
            None,
            worker_backend,
            worker_export_started_at,
            f"Worker '{worker_agent_id}' tools could not be built ({exc}) — "
            "running without the worker.",
        )

    # 4. minio_upload_file downloads the file it uploads from the
    # worker backend; unbound, it reports clearly when called.
    if worker_backend is not None:
        worker_tools = _bind_upload_tool(
            worker_tools,
            worker_backend,
            agent_id=worker_agent_id,
            session_id=session_id,
            execution_id=execution_id,
        )

    # 5. The worker's hook middleware has its own budget pool: only
    # this build site passes worker_budget, so only this middleware
    # enforces the worker cap (the GP subagent shares the caller's).
    worker_hook = HookMiddleware.for_subagent(
        hook_middleware,
        extra_capabilities=WORKER_EXTRA_CAPABILITIES,
        allowed_tools=list(worker_version.allowed_tools or []),
        worker_budget=WorkerBudget.from_mission(mission),
    )
    # The run's notes report the worker's spend from this meter.
    try:
        hook_middleware.worker_meter = worker_hook
    except Exception:  # noqa: BLE001 — a middleware double without attrs
        pass
    if worker_backend is not None:
        _attach_auto_uploader(
            hook_middleware, worker_tools, worker_backend, worker_export_started_at, worker_hook
        )
    try:
        runnable = build_deep_agent(
            tools=worker_tools,
            system_prompt=worker_version.prompt_text,
            skills=None,
            model_config=version_model_config(worker_version),
            middleware=[worker_hook],
            backend=worker_backend,
            response_format=WORKER_RESPONSE_FORMAT,
            # The worker's own output cap (not the agent's).
            role="worker",
        )
    except Exception as exc:  # noqa: BLE001 — worker never breaks a run
        logger.warning("Worker agent could not be built: %s", exc)
        return (
            None,
            worker_backend,
            worker_export_started_at,
            f"Worker '{worker_agent_id}' could not be built ({exc}) — running without the worker.",
        )
    worker = {
        "name": worker_name,
        "description": WORKER_SUBAGENT_DESCRIPTION,
        "runnable": runnable,
    }
    note = f"Worker '{worker_name}' ready" + (
        f" (sandbox backend: {worker_backend.id})"
        if worker_backend is not None
        else " (in-memory file backend)"
    )
    return worker, worker_backend, worker_export_started_at, note
