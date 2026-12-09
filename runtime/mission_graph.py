"""Mission Graph — the top-level LangGraph for one workflow family (Layer 3).

Flow: START → understand → router → capability graph and/or deep agent →
validate → END.

Routing is driven by `mission.execution.mode`:
- `deterministic`: only the Capability Graph runs.
- `autonomous`: only the Deep Agent runs.
- `hybrid` (default): Capability Graph first; the Deep Agent runs only if
  the collected evidence is too thin (fewer than MIN_EVIDENCE items).

LangGraph is also allowed to call plain Python nodes and Capability Graphs
directly — a Deep Agent is not required for fixed workflows.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import re
import threading
import time
from typing import TYPE_CHECKING

from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph

from app.config import settings
from infra.mlflow_setup import setup_mlflow_tracing
from runtime.agents.registry import (
    canonical_capability_name,
    resolve_agent,
    resolve_capability,
)
from runtime.observability_resilience import (
    filter_observability_errors,
    is_observability_transport_error,
)
from runtime.security import detect_injection_signals
from runtime.state import MissionState

if TYPE_CHECKING:
    from runtime.harness.schema import MissionHarness

logger = logging.getLogger(__name__)

# MLflow tracing for this process (API worker, eval script, langgraph dev
# server — all import this module). Never raises; logs and continues
# without tracing when the server is down.
setup_mlflow_tracing()

# Below this much SUBSTANTIVE evidence after the Capability Graph, a
# hybrid mission escalates to the Deep Agent for further investigation.
# Substantive = real findings (fault / maintenance / document /
# relation). "error" items (a store was down) and "empty" items (a store
# was consulted and had nothing) do NOT count: previously every item
# counted, so a run with all four stores down still had 4 evidence
# items and never escalated — the Deep Agent never got the chance to
# investigate the outage itself.
MIN_EVIDENCE_FOR_HYBRID = 3

# Human-in-the-loop (docs/interrupt.md): a run that keeps hitting
# gated tools pauses again instead of failing — but not forever.
# Default only: the live cap is
# ``harness.flow_subgraph.max_interrupts_per_run`` (schema default
# mirrors this constant); this name stays for direct importers.
MAX_INTERRUPTS_PER_RUN = 10

_SUBSTANTIVE_EVIDENCE_KINDS = frozenset({"fault", "maintenance", "document", "relation"})


def _substantive_evidence_count(evidence: list | None) -> int:
    return sum(
        1 for item in (evidence or []) if (item or {}).get("kind") in _SUBSTANTIVE_EVIDENCE_KINDS
    )


# Tokens one lark_send_message costs the run's own-turns budget
# (tool-call JSON + result JSON, measured with estimate_tokens,
# ceil(chars / 4): 125 tok for a 1-task DM, 198 for a typical 3-task
# DM, 434 for a long 8-task DM — 256 covers the typical send with
# margin; a very long DM costs more, the history trim still guards
# the run).
TOKENS_PER_SEND = 256


def _effective_tool_budget_max_calls(
    harness: MissionHarness,
    input_data: dict | None,
    history_budget_tokens: int,
    reserved_history_tokens: int,
) -> dict[str, int]:
    """Mission tool_budget.max_calls, with a context-derived send cap.

    Only remind runs (input mode == "remind_tasks") get the derived
    cap: the run's own-turns budget (history budget minus the reserved
    history block) divided by TOKENS_PER_SEND, floored at 1 send — a
    batch reminder may use the context it has, no more. All other
    runs keep the mission's fixed caps (the anti-spam guard for
    chat). On any unexpected input the harness default is returned
    and the run never crashes on the cap computation.
    """
    merged = dict(harness.tool_budget.max_calls or {})
    try:
        if not isinstance(input_data, dict):
            return merged
        if input_data.get("mode") != "remind_tasks":
            return merged
        if "lark_send_message" not in set(harness.tool_budget.tools or []):
            return merged
        available = int(history_budget_tokens) - int(reserved_history_tokens)
        merged["lark_send_message"] = max(1, available // TOKENS_PER_SEND)
    except Exception:  # noqa: BLE001 — fall back to the harness default
        logger.warning("Falling back to harness max_calls for the remind send cap")
    return merged


def _tools_prompt_text(tools: list) -> str:
    """Text a model would be shown for these tools (name, description, args)."""
    return "".join(
        getattr(t, "name", "")
        + (getattr(t, "description", "") or "")
        + json.dumps(getattr(t, "args", {}) or {}, default=str)
        for t in tools
    )


# --- Nodes ---
async def understand_mission(state: MissionState) -> dict:
    """Validate the execution input and sketch the plan from the mission."""
    mission = state.get("mission") or {}
    input_data = state.get("input") or {}
    errors: list[str] = []

    required = (mission.get("input_schema") or {}).get("required", []) or []
    missing = [f for f in required if f not in input_data]
    if missing:
        errors.append(f"Missing required input fields: {missing}")

    mode = (mission.get("execution") or {}).get("mode", "hybrid")
    plan = [
        {"step": capability, "status": "pending"}
        for capability in (mission.get("capabilities") or [])
    ]
    return {
        "mode": mode,
        "plan": plan,
        "status": "RUNNING",
        "errors": errors,
    }


async def capability_node(state: MissionState) -> dict:
    """Run the mission's Capability Graphs (deterministic subgraphs).

    Each named capability maps to a reusable LangGraph subgraph. Unknown
    capability names are recorded as errors instead of failing the run.
    """
    mission = state.get("mission") or {}
    capabilities = mission.get("capabilities") or []
    # Capability names do double duty — they route the capability node
    # AND gate tools in registry.check(). The fault tools
    # get_sensor_data (sensor_data) and query_asset_relationships
    # (asset_relations) need their capability declared on the mission
    # or the agent never receives them, even though the agent lists
    # all six tools in allowed_tools. Aliases map to the same
    # fault_analysis subgraph (deduped by `ran` below), so declaring
    # them costs no extra subgraph run. Builders live in the
    # capability registry (runtime/agents/registry.py) — a new
    # capability registers itself instead of editing this file.
    new_evidence: list = []
    errors: list[str] = []
    result_update: dict = {}
    ran: set[str] = set()
    for capability in capabilities:
        graph_name = canonical_capability_name(capability)
        if graph_name is None:
            errors.append(f"Capability not implemented: {capability}")
            continue
        if graph_name in ran:
            continue
        ran.add(graph_name)
        try:
            builder = resolve_capability(capability)
            assert builder is not None  # canonical name implies a builder
            subgraph = builder()
            before = len(state.get("evidence") or [])
            out = await subgraph.ainvoke(dict(state))
            after_evidence = out.get("evidence") or []
            new_evidence.extend(after_evidence[before:])
            if out.get("result"):
                result_update = out["result"]
        except Exception as exc:  # noqa: BLE001 — capability failure is state
            errors.append(f"Capability {graph_name} failed: {exc}")
    updates: dict = {"evidence": new_evidence, "errors": errors}
    if result_update:
        updates["result"] = result_update
    return updates


def _resolve_agent_version(agent_id: str) -> tuple[object | None, bool, bool]:
    """Resolve the active AgentVersion + drift flag for one agent.

    Returns ``(agent_version, drift, resolution_failed)``.
    ``resolution_failed`` is True only when the store call itself
    raised — "no active version" is not a failure (``(None, False,
    False)``). Best-effort and never raising: any failure returns
    ``(None, False, True)`` and the caller records an explicit note
    that the run proceeds without the pinned allowed_tools gate
    (see :func:`_ungated_version_note`) instead of silently falling
    back to pre-versioning behaviour. Shared by ``run_mission``
    (every execution, so capability-only runs record their version
    too) and ``deep_agent_node``.
    """
    if not agent_id:
        return None, False, False
    agent_version = None
    try:
        from app.core.db import SessionLocal
        from app.services import agent_version_service

        _db = SessionLocal()
        try:
            agent_version = agent_version_service.get_active_version(_db, agent_id)
        finally:
            _db.close()
    except Exception as exc:  # noqa: BLE001 — versioning never breaks a run
        logger.debug("Could not resolve active agent version for %s: %s", agent_id, exc)
        return None, False, True
    if agent_version is None:
        return None, False, False
    drift = False
    try:
        from app.services import agent_version_service

        _, live_digest = agent_version_service.compute_tool_manifest()
        drift = live_digest != agent_version.manifest_sha256
        if drift:
            logger.warning(
                "Agent %s v%d: live tool manifest drifted from the pinned one",
                agent_id,
                agent_version.version,
            )
    except Exception as exc:  # noqa: BLE001 — drift is advisory
        logger.debug("Could not compute live tool manifest: %s", exc)
    return agent_version, drift, False


async def _resolve_agent_version_async(
    agent_id: str,
) -> tuple[object | None, bool, bool]:
    """Async twin of :func:`_resolve_agent_version` (Phase D, R4a).

    Same contract — ``(agent_version, drift, resolution_failed)``,
    best-effort, never raising — but the version read goes through
    ``agent_version_service.get_active_version_async`` on an
    ``AsyncSession`` opened on the run's event loop. The sync twin
    stays for sync callers (tests patch it as a seam) and for the
    sync ``run_mission`` wrapper path; every async call site uses
    this twin.
    """
    if not agent_id:
        return None, False, False
    agent_version = None
    try:
        from app.core.db import AsyncSessionLocal
        from app.services import agent_version_service

        _db = AsyncSessionLocal()
        try:
            agent_version = await agent_version_service.get_active_version_async(_db, agent_id)
        finally:
            await _db.close()
    except Exception as exc:  # noqa: BLE001 — versioning never breaks a run
        logger.debug("Could not resolve active agent version for %s: %s", agent_id, exc)
        return None, False, True
    if agent_version is None:
        return None, False, False
    drift = False
    try:
        from app.services import agent_version_service

        _, live_digest = agent_version_service.compute_tool_manifest()
        drift = live_digest != agent_version.manifest_sha256
        if drift:
            logger.warning(
                "Agent %s v%d: live tool manifest drifted from the pinned one",
                agent_id,
                agent_version.version,
            )
    except Exception as exc:  # noqa: BLE001 — drift is advisory
        logger.debug("Could not compute live tool manifest: %s", exc)
    return agent_version, drift, False


def _ungated_version_note(agent_id: str, resolution_failed: bool) -> str:
    """Note recorded when a mission runs without the pinned gate.

    The run still proceeds (pre-versioning fallback: env model +
    registry prompt, capability check only) — but the execution
    record must say so, instead of looking like a normal gated run.
    """
    if resolution_failed:
        return (
            f"Agent version could not be resolved for agent '{agent_id}' "
            "(store error) — running without the pinned allowed_tools gate."
        )
    return (
        f"No active AgentVersion for agent '{agent_id}' — running "
        "without the pinned allowed_tools gate (pre-versioning fallback)."
    )


class _LazyWorkerSubagent:
    """Lazy worker compile (phase 2, §C3).

    The worker used to build unconditionally on every run
    (``deep_agent_node`` awaited :func:`_build_worker_subagent` before
    either branch), although only the ``file`` flow can call it — 11/12
    flows paid the version + sandbox + compile cost for nothing.

    The holder builds at most once per run, on first :meth:`resolve`,
    and caches the ``_build_worker_subagent`` 4-tuple
    (``worker, backend, export_started_at, note``). It never raises:
    a build failure is cached as ``worker=None`` + a note saying why
    (the best-effort contract of the eager build is preserved).

    Who resolves it, and when:

    - Flow branch: the flow subgraph resolves it, inside ``_run_flow``,
      only when the routed flow lists ``task`` in its tools — the
      route node has already picked the flow by then, so "lazy" is
      real: other flows never trigger a build. See
      ``runtime/subgraph/flow.py::build_flow_subgraph``
      (``worker_subagent_provider``).
    - Free-form branch: there is no flow declaration to key on, so the
      branch resolves eagerly before building the agent — same
      behaviour as before, through the same holder.

    ``failed`` is True only when a worker was declared and the build
    failed (``note`` set, ``worker`` None). A mission with no
    ``subagents`` declaration resolves to ``worker=None`` with
    ``note=None`` — not a failure, just no worker.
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
            (
                self.worker,
                self.backend,
                self.export_started_at,
                self.note,
            ) = await _build_worker_subagent(*self._args)
        except Exception as exc:  # noqa: BLE001 — worker never breaks a run
            logger.warning("Worker agent could not be built: %s", exc)
            self.worker = None
            self.backend = None
            self.export_started_at = None
            self.note = f"Worker could not be built ({exc}) — running without the worker."
        return self.worker, self.backend, self.export_started_at, self.note


async def _build_worker_subagent(mission, state, context, hook_middleware, registry):
    """Compile the declared worker subagent (agent_lark_worker, B3).

    Async (Phase D): the worker version + sandbox resolves await the
    async service impls.

    Reads ``mission["execution"]["subagents"]`` — the first entry with
    an ``agent_id`` is the worker. Best-effort and never raising: any
    failure returns ``(None, None, None, note)`` and the run proceeds
    without the worker (the calling agent just cannot delegate file
    work). Returns ``(worker, backend, export_started_at, note)``
    where ``worker`` is the CompiledSubAgent dict (``{"name",
    "description", "runnable"}``) for the ``task`` tool, ``backend``
    is the worker's session sandbox backend (None on the in-memory
    fallback), and ``export_started_at`` is the export clock for that
    backend (None when there is no backend).
    """
    from runtime.deep_agent import (
        WORKER_RESPONSE_FORMAT,
        WORKER_SUBAGENT_DESCRIPTION,
        WORKER_SUBAGENT_NAME,
        build_deep_agent,
    )
    from runtime.hooks.middleware import HookMiddleware

    subs = (mission.get("execution") or {}).get("subagents") or []
    decl = next(
        (s for s in subs if isinstance(s, dict) and s.get("agent_id")),
        None,
    )
    if decl is None:
        return None, None, None, None
    worker_agent_id = str(decl["agent_id"])
    worker_name = str(decl.get("name") or WORKER_SUBAGENT_NAME)
    session_id = state.get("session_id") or ""
    execution_id = state.get("execution_id") or ""

    # 1. The worker's pinned version (prompt / model / temperature /
    # allowed_tools). Without an active version there is no worker —
    # the operator seeds it with `make seed-agent AGENT=<id>`.
    worker_version, _, _ = await _resolve_agent_version_async(worker_agent_id)
    if worker_version is None:
        return (
            None,
            None,
            None,
            f"Worker '{worker_agent_id}' has no active AgentVersion — "
            "run make seed-agent AGENT=agent_lark_worker.",
        )

    # 2. The worker's session sandbox backend (same session as the
    # caller; one sandbox per session — resolve_session_sandbox
    # re-attaches by id). Best-effort: a missing server or a disabled
    # switch falls back to the in-memory backend and the worker runs
    # without `execute` (its minio_upload_file then reports clearly).
    worker_backend = None
    worker_export_started_at: float | None = None
    if decl.get("sandbox") is True and session_id:
        try:
            from app.core.db import AsyncSessionLocal
            from app.services import sandbox_service

            _sdb = AsyncSessionLocal()
            try:
                worker_backend = await sandbox_service.resolve_session_sandbox_async(
                    _sdb,
                    session_id=session_id,
                    agent_id=worker_agent_id,
                    mission_id=state.get("mission_id") or "",
                    execution_config=mission.get("execution") or {},
                )
            finally:
                await _sdb.close()
        except Exception as exc:  # noqa: BLE001 — sandbox never breaks a run
            logger.warning("Worker sandbox backend unavailable: %s", exc)
            worker_backend = None
        if worker_backend is not None:
            worker_export_started_at = time.time()
            # Phase F: the clock-skew probe runs a sandbox command
            # (sync SDK I/O) — await the async twin, or run the sync
            # begin off-loop for a backend without one.
            begin_async = getattr(worker_backend, "begin_run_export_async", None)
            if callable(begin_async):
                await begin_async(worker_export_started_at)
            else:
                begin = getattr(worker_backend, "begin_run_export", None)
                if callable(begin):
                    await asyncio.to_thread(begin, worker_export_started_at)

    # 3. The worker's tools: the registry filtered by a worker
    # context — the caller's capabilities plus the worker-only ones
    # (web_research for tavily, minio for minio_upload_file,
    # worker_rag for search_worker_documents via RAG MCP), and the worker
    # version's allowed_tools (which gates its write tools). Lark
    # write tools are excluded: they are not in the worker's
    # allowed_tools, so the registry check drops them.
    worker_context = dict(context)
    worker_context["capabilities"] = list(
        dict.fromkeys(
            [
                *(context.get("capabilities") or []),
                "web_research",
                "minio",
                "worker_rag",
            ]
        )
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

    # 4. Bind minio_upload_file to the worker backend (per-run, so the
    # tool can download the file it uploads). Without a backend the
    # tool stays unbound and reports clearly when called.
    if worker_backend is not None:
        try:
            from runtime.tools.minio_tools import bind_minio_upload_backend

            bound_tools = []
            for tool in worker_tools:
                if getattr(tool, "name", None) == "minio_upload_file":
                    tool = bind_minio_upload_backend(
                        tool,
                        worker_backend,
                        agent_id=worker_agent_id,
                        session_id=session_id or None,
                        execution_id=execution_id,
                    )
                bound_tools.append(tool)
            worker_tools = bound_tools
        except Exception as exc:  # noqa: BLE001 — worker never breaks a run
            logger.warning("Could not bind minio_upload_file: %s", exc)

    # 5. The worker's hook middleware (subagent mode, sharing the
    # caller's counters) + model config + compiled runnable. The
    # worker has no SkillsMiddleware and no GP subagent of its own:
    # its behaviour is fully specified by its version prompt, and its
    # backend is separate from the caller's, so the caller's skill
    # files would not be visible to it anyway.
    # Phase 6 (final, W2): the worker does NOT share the caller's
    # counters — it gets its own budget pool (WorkerBudget: per-mission
    # YAML override else the global config defaults; max 10 tool calls
    # per run by default, token cap off — see
    # runtime/mission_runtime.WorkerBudget). This is the single
    # mechanism that distinguishes a worker call from a main/GP call:
    # only this build site passes worker_budget, so only this
    # middleware instance enforces the worker cap. The GP subagent
    # keeps sharing the caller's pool (runtime/deep_agent.py).
    from runtime.mission_runtime import WorkerBudget

    worker_hook = HookMiddleware.for_subagent(
        hook_middleware,
        extra_capabilities=("web_research", "minio", "worker_rag"),
        allowed_tools=list(worker_version.allowed_tools or []),
        worker_budget=WorkerBudget.from_mission(mission),
    )
    worker_model_cfg = settings.model_copy(
        update={
            "llm_model": worker_version.model,
            "llm_temperature": worker_version.temperature,
            # Per-agent provider — same mechanism as version_cfg above
            # (2026-12-08, direct Anthropic for agent_lark_worker).
            # getattr: version doubles may not carry provider yet.
            "agent_llm_provider": getattr(worker_version, "provider", "") or "",
        }
    )
    try:
        runnable = build_deep_agent(
            tools=worker_tools,
            system_prompt=worker_version.prompt_text,
            skills=None,
            model_config=worker_model_cfg,
            middleware=[worker_hook],
            backend=worker_backend,
            response_format=WORKER_RESPONSE_FORMAT,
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


def _load_agent_session_limits(agent_id: str) -> dict | None:
    """Best-effort live-row session_history limits for one agent.

    Only used when the resolved AgentVersion carries no limits (older
    versions predate the field). Never raises: any failure means the
    caller falls back to the global caps.
    """
    if not agent_id:
        return None
    try:
        from app import models
        from app.core.db import SessionLocal

        _db = SessionLocal()
        try:
            agent = _db.get(models.Agent, agent_id)
            if agent is None or not agent.session_history:
                return None
            return dict(agent.session_history)
        finally:
            _db.close()
    except Exception as exc:  # noqa: BLE001 — limits never break a run
        logger.debug("Could not load agent %s session limits: %s", agent_id, exc)
        return None


async def _load_agent_session_limits_async(agent_id: str) -> dict | None:
    """Async twin of :func:`_load_agent_session_limits` (Phase D,
    R4a) — same best-effort contract, async repo read."""
    if not agent_id:
        return None
    try:
        from app.core.db import AsyncSessionLocal
        from app.repositories.async_agent_repository import AsyncAgentRepository

        _db = AsyncSessionLocal()
        try:
            agent = await AsyncAgentRepository(_db).get(agent_id)
            if agent is None or not agent.session_history:
                return None
            return dict(agent.session_history)
        finally:
            await _db.close()
    except Exception as exc:  # noqa: BLE001 — limits never break a run
        logger.debug("Could not load agent %s session limits: %s", agent_id, exc)
        return None


async def _apply_todo_approval(
    state: MissionState, mission: dict, input_data: dict, approval: dict
) -> dict:
    """Apply F11 todo approval decisions from a Lark card (phase 3).

    No agent runs: each approval id is decided through
    ``mission_runtime_service.apply_approval`` (approve → the todo
    joins the active list; reject → kept as rejected for audit) and
    the answer reports every decision. The result fills the
    mission's required output-schema keys so ``validate_results``
    passes the run — an approval turn is a successful execution, not
    an empty one.
    """
    from runtime.mission_runtime import resolve_run_mission_runtime

    decision = str(approval.get("decision") or "")
    if decision not in ("approve", "reject"):
        return {"errors": [f"Invalid todo approval decision {decision!r}"]}
    if resolve_run_mission_runtime(mission, state, input_data) is None:
        return {"errors": ["Todo approval without a determined mission runtime — refusing"]}
    from app.services import mission_runtime_service as service

    raw_ids = approval.get("approval_ids") or []
    if not raw_ids:
        # Phase 6 (F6 hardening): a card tap that names no approval
        # id carries no decision — the frame refuses these before
        # enqueue, but a direct dispatch must refuse too, not answer
        # "done" for nothing.
        return {"errors": ["Todo approval without any approval id — refusing"]}
    lines: list[str] = []
    try:
        for raw_id in raw_ids:
            try:
                approval_id = int(raw_id)
            except (TypeError, ValueError):
                lines.append(f"- việc #{raw_id}: id không hợp lệ")
                continue
            row, outcome = await service.apply_approval_async(
                approval_id, decision, expected_chat_id=approval.get("chat_id")
            )
            if row is None:
                lines.append(f"- việc #{approval_id}: không tìm thấy (có thể đã xử lý rồi)")
            elif outcome == "approved":
                lines.append(f"- đã thêm vào todo list: {row.get('content')}")
            elif outcome == "rejected":
                lines.append(f"- đã bỏ: {row.get('content')}")
            elif outcome == "capped":
                lines.append(
                    "- chưa thêm được (todo list đã đủ cap): "
                    f"{row.get('content')} — vẫn chờ phê duyệt"
                )
            elif outcome == "runtime_inactive":
                lines.append(
                    "- việc này thuộc phiên làm việc đã kết thúc "
                    f"({row.get('content')}) — không đổi, cần tạo lại trong phiên mới"
                )
            elif outcome == "wrong_chat":
                lines.append(
                    f"- việc #{approval_id}: không thuộc chat này — không đổi"
                )
            else:  # not_pending
                lines.append(f"- việc #{approval_id}: đã xử lý trước đó, không đổi")
    except Exception as exc:  # noqa: BLE001 — a failed decision is a failed run
        return {"errors": [f"Todo approval failed: {exc}"]}
    verb = "đồng ý thêm việc" if decision == "approve" else "từ chối thêm việc"
    answer = f"Bạn đã {verb}:\n" + "\n".join(lines) if lines else f"Bạn đã {verb}."
    result: dict = {"answer": answer}
    required_keys = list((mission.get("output_schema") or {}).get("properties", {}).keys())
    if "summary" in required_keys:
        result["summary"] = answer
    if "actions_taken" in required_keys:
        result["actions_taken"] = []
    if "files" in required_keys:
        result["files"] = []
    evidence = [
        {
            "source": "todo_approval",
            "kind": "summary",
            "summary": answer,
            "stub": False,
        }
    ]
    return {
        "evidence": evidence,
        "result": result,
        "notes": ["Todo approval applied from Lark card"],
        "errors": [],
    }


async def deep_agent_node(state: MissionState) -> dict:
    """Run the autonomous Deep Agent (Layer 4) with permission-filtered tools.

    If no LLM is configured (or the deep-agents package/model fails), the
    error is recorded in state and validation decides the outcome — the
    graph never crashes on a missing model.

    Phase D note: the node is async and its DB reads are async too
    (agent version / sandbox / session-history limits / LTM via the
    ``*_async`` / ``a*`` twins on ``AsyncSession``; the hook dispatch
    is ``adispatch``). Phase F: the sandbox export is async as well
    (``export_output_files_async``; MinIO via ``to_thread`` in the
    artifact sink). Remaining sync I/O in this node: the
    checkpointer fallback (Phase G).
    """
    mission = state.get("mission") or {}
    input_data = state.get("input") or {}
    # "input" + "execution_config" feed Layer 4 execution scoping in the
    # registry: tools taking asset_id are wrapped to refuse any asset
    # other than this execution's, unless the mission opts out with
    # execution_config.allow_cross_asset.
    context = {
        "mission_id": state.get("mission_id"),
        "execution_id": state.get("execution_id") or "",
        "tenant": "default",
        "capabilities": mission.get("capabilities") or [],
        "input": input_data,
        "execution_config": mission.get("execution") or {},
        "session_id": state.get("session_id") or "",
        "user_id": state.get("user_id"),
    }
    # MDA context_schema (docs/agent-definition.md): the context every
    # run carries has one declared shape (AgentContext). Validate it
    # where it is built — a malformed context fails fast instead of
    # reaching the agent half-built.
    from runtime.agent_context import validate_agent_context

    _context_problems = validate_agent_context(context)
    if _context_problems:
        return {"errors": _context_problems}
    try:
        from runtime.deep_agent import (
            build_deep_agent,
            builtin_tools_exclusion,
            run_deep_agent_async,
        )
        from runtime.hooks import (
            HookContext,
            HookEvent,
            HookMiddleware,
            default_registry,
            select_hooks,
        )
        from runtime.middleware import TokenAuditCallbackHandler
        from runtime.tools.mcp_adapter import (
            effective_mcp_capabilities,
            load_mcp_tools_async,
            mission_uses_mcp_tools,
        )
        from runtime.tools.registry import registry

        # Hooks: one registry per run (built-ins, narrowed to the
        # mission's declared hooks when it names any — otherwise all
        # built-ins run). UserPromptSubmit fires before anything else:
        # a blocked input never reaches the agent, the tools, or the
        # version lookup. This is the net for executions that bypass
        # the API router's Layer 1 validation (schedules, admin
        # dispatch) — see runtime/hooks/builtin.py::validate_input.
        hook_registry = default_registry().with_only(select_hooks(mission))
        hook_base = HookContext(
            execution_id=state.get("execution_id") or "",
            mission_id=state.get("mission_id") or "",
            tenant=context.get("tenant") or "default",
            agent_id=mission.get("agent_id") or "",
            mission=mission,
            input=input_data,
        )
        blocked = [
            d
            for d in await hook_registry.adispatch(HookEvent.USER_PROMPT_SUBMIT, hook_base)
            if d.action == "block"
        ]
        if blocked:
            return {"errors": [f"Input blocked by hook: {blocked[0].message}"]}

        # Phase 3 (F11): a todo approval decision from a Lark card.
        # The card tap enqueued this execution with
        # input["todo_approval"] = {approval_ids, decision, chat_id}.
        # Applying it needs no agent run — decide here, before any
        # tool runs, so the turn is just the decision record. The
        # layer-1 gate applies: without a determined runtime (card
        # action / carried record / mode) the decision is refused.
        approval = input_data.get("todo_approval") if isinstance(input_data, dict) else None
        if isinstance(approval, dict) and approval.get("approval_ids"):
            return await _apply_todo_approval(state, mission, input_data, approval)

        # Option C: the active AgentVersion for this mission's agent.
        # run_mission already resolved it for every execution (see
        # run_mission) and put its number in the state — reuse that
        # version by number instead of re-resolving, and keep the
        # drift flag it computed. When the node is called directly
        # without a state version (tests, langgraph dev), resolve the
        # active version here instead. Any failure falls back to the
        # pre-versioning behaviour: env model + registry prompt, and no
        # allowed_tools gate. When a version is active, its allowed
        # tools gate the registry (registry.check enforces
        # context["allowed_tools"]) and its pinned prompt/model/
        # temperature run the agent; the tools themselves still come
        # from the live code registry.
        agent_version = None
        agent_version_drift = bool(state.get("agent_version_drift"))
        agent_id = mission.get("agent_id") or ""
        state_version = state.get("agent_version")
        version_note: str | None = None
        if agent_id and state_version is not None:
            try:
                from app.core.db import AsyncSessionLocal
                from app.services import agent_version_service

                _db = AsyncSessionLocal()
                try:
                    agent_version = await agent_version_service.get_version_async(
                        _db, agent_id, state_version
                    )
                finally:
                    await _db.close()
            except Exception as exc:  # noqa: BLE001 — versioning never breaks a run
                logger.debug(
                    "Could not load agent version %s v%s: %s",
                    agent_id,
                    state_version,
                    exc,
                )
                agent_version = None
        if agent_version is None:
            (
                agent_version,
                agent_version_drift,
                _version_failed,
            ) = await _resolve_agent_version_async(agent_id)
            if agent_id and agent_version is None:
                # The run proceeds without the pinned gate — say so in
                # the record. run_mission notes the same up front, but
                # the node also runs standalone (tests, langgraph dev);
                # the append below dedupes against state notes, so the
                # final record carries it exactly once.
                version_note = _ungated_version_note(agent_id, _version_failed)
        if agent_version is not None:
            context["allowed_tools"] = list(agent_version.allowed_tools or [])

        # Phase 2 (guest scope): the agent object travels in the
        # execution context, so the registry can apply the agent's own
        # scope policy when it builds the tool list. Resolved here so
        # both the flow branch and the free-form branch share one
        # object (the free-form branch reuses it for definition /
        # compile below).
        agent_obj = resolve_agent(agent_id, mission, agent_version)
        context["agent"] = agent_obj
        # Lark scope (agent_lark_me): the agent instance carries this
        # run's input so its scope policy (LarkAgent.scope_tool) can
        # check tool calls against the input's chat_id. Fresh instance
        # per run (resolve_agent), so no state leaks across runs.
        agent_obj.execution_input = context.get("input") or {}

        # Layer 4: MCP tools go through the registry permission check
        # like built-in tools. load_mcp_tools() registers only the MCP
        # tools mapped to a capability (default deny for the rest);
        # get_langchain_tools() then filters everything — built-in and
        # MCP — by the mission's capabilities. Previously MCP tools were
        # appended unfiltered (audit finding, now closed).
        # Gate (tách worker theo agent): only connect to the MCP server
        # when the mission declares a capability an MCP tool maps to.
        # Missions that never use MCP skip the round-trip entirely, so
        # a dead MCP server logs nothing on their runs.
        # RAG MCP gate (option b — expand the gate): the mission's own
        # capabilities never name worker_rag/documents, so the plain
        # gate would skip the rag server even though this run needs
        # it (worker subagent and/or documents retrieval — see
        # effective_mcp_capabilities). The union is load-only: the
        # mission dict and the agent contexts keep their own
        # capabilities, so the registry still hides the rag tools
        # from every agent that was not granted them. The worker is
        # compiled later in this same node, after this load, so it
        # sees the MCP-registered search_worker_documents.
        mcp_capabilities = effective_mcp_capabilities(mission)
        needs_rag_mcp = "worker_rag" in mcp_capabilities
        if mission_uses_mcp_tools(mcp_capabilities):
            await load_mcp_tools_async(mcp_capabilities)
        if needs_rag_mcp:
            # Loud when the rag server did not deliver: URL empty,
            # worker_rag missing from the map, or the load failed.
            # The run continues, but the worker has NO document search:
            # the built-in direct-Qdrant search_worker_documents was
            # removed with PR #21, the rag server is its only source.
            rag_entry = registry.get("search_worker_documents")
            if rag_entry is None or rag_entry.origin != "mcp:rag":
                fallback = (
                    f"search_worker_documents is registered from "
                    f"{rag_entry.origin}, not the rag server"
                    if rag_entry is not None
                    else "the worker has no search_worker_documents tool at all"
                )
                logger.warning(
                    "RAG MCP tools not loaded for mission %s (worker "
                    "subagent / retrieval needs search_worker_documents "
                    "from the rag server): check RAG_MCP_SERVER_URL and "
                    "RAG_MCP_TOOL_CAPABILITIES (worker_rag) — %s",
                    state.get("mission_id") or mission.get("mission_id") or "?",
                    fallback,
                )
        tools = registry.get_langchain_tools(context)
        # Middleware: one handler instance per run, carrying this run's
        # execution context — it logs token usage + tool calls to the DB
        # (best-effort; a logging failure never fails the run). It is
        # passed through the invoke config so it sees the agent's LLM and
        # tool calls; the eval script's mock agent ignores the config, so
        # mock evals keep working with no rows written.
        handler = TokenAuditCallbackHandler(
            execution_id=state.get("execution_id") or "",
            mission_id=state.get("mission_id") or "",
            tenant=context.get("tenant") or "default",
            model=agent_version.model if agent_version is not None else settings.llm_model,
        )
        # Skills: deterministic selection (explicit mission declaration
        # wins, else keyword matching over mission + request — see
        # runtime/skills/). Only the selected skill files are handed to
        # the agent via invoke(files=...); the native deepagents
        # SkillsMiddleware discloses them, and the default in-memory
        # backend stays in use. No matching skill means no skills
        # argument at all — the run behaves exactly as before.
        from runtime.skills import SKILLS_SOURCE, select_skills, skill_files_for_run
        from runtime.skills.map_plan import plan_trace_note, render_plan

        selected_skills = select_skills(mission, input_data)
        skill_sources = [SKILLS_SOURCE] if selected_skills else None
        skill_files = skill_files_for_run(selected_skills) if selected_skills else None
        # Skill maps (Option C): skills that declare a ``map:`` become a
        # plan in the agent's instructions — rendered once here and
        # appended to whichever system prompt runs below (pinned version
        # prompt, admin prompt, or default). The plan is skill-derived
        # runtime context, like the skill files themselves, not part of
        # the pinned prompt text. Skills without a map are unaffected.
        mapped_skills = [s for s in (selected_skills or []) if getattr(s, "map", None) is not None]
        # Direction C — the skill subgraph is the new architecture's
        # core: for pilot missions the map is COMPILED into a LangGraph
        # (one agent per flow, code-owned routing) instead of running
        # one free-form agent with the map as prose. The flow compiler
        # IS the enforcement. The legacy node compiler
        # (runtime/subgraph/node.py) and the plan gate (Phase 3a,
        # runtime/plan_gate.py) were deleted 2026-11-16: neither could
        # run through this node anymore — the flow branch always won
        # the condition, and the gate returned None for every mission
        # — so they were dead code, not a fallback.
        from runtime.harness.registry import effective_harness_async
        from runtime.subgraph.flow import use_flow_subgraph

        execution_cfg = mission.get("execution") or {}
        # Plan B step 2 — parse once per run: resolve the run's
        # harness here, before the first use, and pass the model down
        # (use_flow_subgraph, the hook middleware, the budget and
        # exclusion helpers below) instead of re-resolving it at each
        # call site. Stored on the context beside the agent object
        # (same precedent: context["agent"] above) — the context was
        # already validated, and validate_agent_context only checks
        # the types of the keys it knows, so an extra key is safe.
        _run_harness = await effective_harness_async(state.get("mission_id"), execution_cfg)
        context["harness"] = _run_harness
        use_flow = use_flow_subgraph(
            state.get("mission_id"),
            mapped_skills,
            execution_cfg,
            harness=_run_harness,
        )
        # Phase 3 (mission-runtime todos) + phase 4 (F5/F8/work state):
        # resolve — or, for paths that bypassed the router (scheduled,
        # card, direct dispatch), create — the runtime row for this
        # session. Phase 4 resolves through the F5 rule, so a session
        # idle longer than MISSION_RUNTIME_SESSION_MAX_AGE_DAYS gets a
        # NEW generation here (old row expired, todos kept as audit)
        # instead of the stale row; a fresh session continues the same
        # row and loads its open todos + work state. Best-effort: a DB
        # failure leaves the run without a persisted plan, exactly
        # like a router turn whose write_plan had no DB. The row id
        # is what the end-of-run persist below writes to.
        runtime_id = state.get("mission_runtime_id")
        runtime_todos: list = list(state.get("todos") or [])
        runtime_thread_id: str | None = None
        runtime_work_state: dict = {}
        if state.get("session_id") and state.get("mission_id"):
            try:
                from app.services import mission_runtime_service as _mr_service
                from runtime.mission_runtime import (
                    normalize_work_state,
                    resolve_run_mission_runtime,
                    setup_todos_from_mission,
                )

                _run_runtime = resolve_run_mission_runtime(mission, state, input_data)
                _resolved, _outcome = await _mr_service.resolve_runtime_for_turn_async(
                    mission_id=state.get("mission_id") or "",
                    session_id=state.get("session_id") or "",
                    source=_run_runtime.source if _run_runtime else "classify",
                    setup_todos=setup_todos_from_mission(mission),
                )
                runtime_id = _resolved["id"]
                runtime_thread_id = _resolved["thread_id"]
                runtime_work_state = normalize_work_state(_resolved.get("work_state"))
                if _outcome == "new_generation":
                    logger.info(
                        "Mission runtime: new generation %s for %s/%s (F5 — "
                        "previous generation expired)",
                        _resolved.get("generation"),
                        state.get("session_id"),
                        state.get("mission_id"),
                    )
                _row, _open = await _mr_service.get_runtime_with_open_todos_async(
                    state.get("mission_id") or "",
                    state.get("session_id") or "",
                )
                runtime_todos = list(_open)
            except Exception as exc:  # noqa: BLE001 — todo load never breaks a run
                logger.warning("Mission runtime todo load failed: %s", exc)
        # Human-in-the-loop interrupts (docs/interrupt.md): the mission
        # may gate tools in execution.interrupt_on. Flow mode cannot
        # pause/resume yet — fail fast with a clear error instead of
        # silently running the gated tool.
        interrupt_cfg = None
        try:
            from runtime.interrupt import parse_interrupt_on

            interrupt_cfg = parse_interrupt_on(execution_cfg.get("interrupt_on"))
        except ValueError as exc:
            return {"errors": [f"Invalid execution.interrupt_on: {exc}"]}
        if interrupt_cfg is not None and use_flow:
            return {
                "errors": [
                    "execution.interrupt_on is not supported with "
                    "flow_subgraph.enabled yet (flow resume plumbing is "
                    "a follow-up); remove interrupt_on or disable the flow"
                ]
            }
        # MDA response_format (docs/agent-definition.md): opt-in
        # structured final output. Flow mode cannot use it yet — the
        # flow agents are built by the flow compiler, not this node.
        response_format = None
        try:
            from runtime.agent_context import resolve_response_format

            response_format = resolve_response_format(
                execution_cfg.get("response_format"),
                mission.get("output_schema"),
            )
        except ValueError as exc:
            return {"errors": [f"Invalid execution.response_format: {exc}"]}
        if response_format is not None and use_flow:
            return {
                "errors": [
                    "execution.response_format is not supported with "
                    "flow_subgraph.enabled yet; remove response_format or "
                    "disable the flow"
                ]
            }
        plan_block = "\n\n".join(render_plan(s.map) for s in mapped_skills) if mapped_skills else ""
        # Option B session history (docs/sessions.md): prior turns of
        # this execution's session, rendered into the system prompt in
        # ALL branches below (pinned version prompt, admin prompt,
        # default) — the agent reads back what earlier runs did. The
        # block is measured against its own budget at render time
        # (charged to the history slice of the context budget, not the
        # system-prompt bucket), so the prefix check below measures the
        # prompt WITHOUT it (see prompt_for_budget).
        #
        # Per-agent limits: the pinned AgentVersion carries the agent's
        # session_history when it was snapshotted with one; older
        # versions predate the field, so fall back to the live agent
        # row, then to the global caps. The load-time cap in
        # session_service is the global safety net; re-capping here
        # enforces the agent's own (possibly tighter) limit, and the
        # omitted counts add up.
        from runtime.session_history import (
            cap_turns,
            render_session_history,
            resolve_session_limits,
        )

        _history = state.get("session_history") or {}
        _version_limits = (
            getattr(agent_version, "session_history", None) if agent_version is not None else None
        )
        _limits = resolve_session_limits(
            version_limits=_version_limits,
            agent_limits=(
                await _load_agent_session_limits_async(agent_id) if not _version_limits else None
            ),
        )
        _shown_turns, _render_omitted = cap_turns(_history.get("turns") or [], limits=_limits)
        _shown_omitted = (_history.get("omitted") or 0) + _render_omitted
        history_block = render_session_history(
            _shown_turns,
            omitted=_shown_omitted,
            session_id=state.get("session_id"),
            limits=_limits,
            agent_id=agent_id or None,
        )
        # Long-term memory (runtime/long_term_memory.py): turns the
        # budget trimmed away in earlier executions, keyword-retrieved
        # against this execution's input. One assembly function
        # (past_context_block) joins the history block with the LTM
        # block into a single deduped block — same injection points
        # (flow/node subgraphs via run_*_subgraph, free-form via the
        # system prompt) — and its tokens are reserved from the
        # history slice by the middleware (reserved_history_tokens,
        # below), so the slice is shared instead of overspent.
        _session_id = state.get("session_id") or ""
        if _session_id:
            # Turns the per-agent re-cap drops here are encoded before
            # they are forgotten (the load-time cap already encoded
            # its own drops in session_service.load_session_history).
            _shown_ids = {t.get("execution_id") for t in _shown_turns}
            _dropped_turns = [
                t for t in (_history.get("turns") or []) if t.get("execution_id") not in _shown_ids
            ]
            if _dropped_turns:
                from runtime.long_term_memory import aencode_texts
                from runtime.session_history import render_turn

                await aencode_texts(
                    _session_id,
                    state.get("execution_id") or "",
                    [render_turn(t, i + 1) for i, t in enumerate(_dropped_turns)],
                    source="session_cap",
                )
            from runtime.long_term_memory import apast_context_block

            history_block = await apast_context_block(
                _session_id,
                json.dumps(input_data or {}, ensure_ascii=False),
                history_block=history_block,
                shown_execution_ids={t.get("execution_id") for t in _shown_turns},
            )
        # Phase 4 (work state, B3 cách (ii)): the previous execution's
        # leftovers ride as one block beside the history block, so the
        # agent continues the unfinished work instead of starting
        # over. Appended AFTER the LTM join so its tokens count in the
        # reserved-history estimate below. Pending-approval/rejected
        # todos never appear here — work state carries artifacts +
        # outcome only; the active todo list is loaded separately and
        # already excludes them (F11).
        from runtime.mission_runtime import render_base_config_block, render_work_state_block

        _work_state_block = render_work_state_block(runtime_work_state)
        if _work_state_block:
            history_block = (
                f"{history_block}\n\n{_work_state_block}" if history_block else _work_state_block
            )
        _base_config_block = render_base_config_block(mission)
        if _base_config_block:
            history_block = (
                f"{history_block}\n\n{_base_config_block}"
                if history_block
                else _base_config_block
            )
        # Hooks (in-agent half): one middleware instance per run, over
        # the same registry the node already dispatched UserPromptSubmit
        # on. It denies dangerous tool calls, injects feedback on tool
        # results, and forces extra turns when the agent wants to stop
        # with no evidence gathered (see runtime/hooks/middleware.py).
        # The stop cap comes from execution.stop_max_continues.
        # reserved_history_tokens: the history/LTM blocks rendered
        # above already occupy part of the history slice, so the
        # trim budget for the run's own turns is the mission's
        # effective history budget (HISTORY_TOKENS, or HISTORY +
        # RETRIEVAL for missions without pre-retrieval — see
        # effective_history_tokens) minus those (a fresh session
        # with no history keeps the full slice for its own turns).
        # Phase 2 (mission_runtime, layer 2): the run's determined
        # runtime — carried in execution_input by the router, or
        # derived here by rules for runs that bypassed the router
        # (scheduled mode / card action). It rides into the
        # middleware, which denies `task` while it is undetermined
        # (see runtime/mission_runtime.resolve_run_mission_runtime).
        from runtime.mission_runtime import resolve_run_mission_runtime

        _run_runtime = resolve_run_mission_runtime(mission, state, input_data)
        from runtime.context_budget import (
            default_max_result_tokens,
            effective_history_tokens,
            estimate_tokens,
        )
        from runtime.harness.registry import harness_requires_output_files

        # The run's own-turns budget (history budget minus the reserved
        # history block) — bound once so the middleware args and the
        # remind send-cap derivation below read the same numbers.
        _history_budget_tokens = effective_history_tokens(mission, harness=_run_harness)
        _reserved_history_tokens = estimate_tokens(history_block)

        hook_middleware = HookMiddleware(
            hook_registry,
            execution_id=state.get("execution_id") or "",
            mission_id=state.get("mission_id") or "",
            tenant=context.get("tenant") or "default",
            agent_id=mission.get("agent_id") or "",
            mission=mission,
            input_data=input_data,
            evidence_count=len(state.get("evidence") or []),
            max_continues=int((mission.get("execution") or {}).get("stop_max_continues", 3)),
            session_id=state.get("session_id") or "",
            allowed_tools=list(context.get("allowed_tools") or []),
            capabilities=list(context.get("capabilities") or []),
            reserved_history_tokens=_reserved_history_tokens,
            history_budget_tokens=_history_budget_tokens,
            output_files_required=harness_requires_output_files(
                state.get("mission_id"), execution_cfg, harness=_run_harness
            ),
            sequential_tool_names=frozenset(_run_harness.tool_calls.sequential),
            tool_budget_tools=frozenset(_run_harness.tool_budget.tools),
            # None = derive from the window ratio (TOOL_RESULT_SHARE);
            # an explicit YAML value overrides, 0 disables the budget.
            tool_budget_max_result_tokens=(
                _run_harness.tool_budget.max_result_tokens
                if _run_harness.tool_budget.max_result_tokens is not None
                else default_max_result_tokens()
            ),
            tool_budget_max_calls=_effective_tool_budget_max_calls(
                _run_harness,
                input_data,
                _history_budget_tokens,
                _reserved_history_tokens,
            ),
            # The run's agent object, so hooks can read per-run agent
            # state (e.g. the Lark agent's set of groups this run
            # created — guard_destructive_target accepts those as
            # targets). Resolved above, before this middleware.
            agent=context.get("agent"),
            # Phase 2: the run's determined mission runtime (or None
            # when undetermined — the middleware then denies `task`).
            mission_runtime=_run_runtime.to_dict() if _run_runtime else None,
            # The run's resolved harness (see the parse-once resolve
            # above): hooks read the model off it instead of
            # re-resolving (deny_builtin_tools,
            # limit_large_report_write).
            harness=_run_harness,
        )
        # Part 1 (b): the per-run middleware list. For missions that
        # must not see any built-in tool (hotel only), append the
        # exclusion middleware — it hides the 9 deepagents built-ins
        # from the model request and rejects them at the call boundary.
        # Other missions keep the default list (fault_analysis needs
        # `execute` in its sandbox). See
        # runtime/deep_agent.py::builtin_tools_exclusion.
        middleware = [hook_middleware]
        exclusion = builtin_tools_exclusion(
            state.get("mission_id"),
            execution_cfg,
            harness=_run_harness,
            agent=agent_obj,
        )
        if exclusion is not None:
            middleware.append(exclusion)
        # Direction C: flow agents get their own hook middleware whose
        # registry excludes stop_completion — a flow agent that stops
        # without tools is usually asking the guest a question (dates
        # missing at booking), not failing to gather evidence, so
        # forcing extra turns wastes calls and risks forced tool use.
        # A shallow copy shares the events list (flow hook events still
        # appear in the run's hook_events) but keeps its own counters;
        # the original instance is unused on the flow path, so its
        # `continues` stays 0 truthfully. No plan gate is attached —
        # the flow compiler IS the enforcement.
        flow_middleware = middleware
        if use_flow:
            flow_hook_middleware = copy.copy(hook_middleware)
            flow_hook_middleware.registry = hook_registry.with_only(
                [n for n in hook_registry.handler_names() if n != "stop_completion"]
            )
            flow_middleware = [flow_hook_middleware]
            if exclusion is not None:
                flow_middleware.append(exclusion)
        # Sandbox backend (docs/sandbox.md): when the mission opts in
        # (execution.sandbox: true) and this run has a session, the
        # agent's file tools + `execute` run inside that session's
        # OpenSandbox sandbox instead of the in-memory StateBackend.
        # Resolution is best-effort and never breaks a run: a missing
        # server, a dead sandbox, or a disabled switch falls back to
        # the default backend, with a note on the execution. The
        # backend handle lives only for this run — the sandbox itself
        # persists server-side and the next run re-attaches by id.
        sandbox_backend = None
        sandbox_note = None
        if (mission.get("execution") or {}).get("sandbox") is True and state.get("session_id"):
            try:
                from app.core.db import AsyncSessionLocal
                from app.services import sandbox_service

                _sdb = AsyncSessionLocal()
                try:
                    sandbox_backend = await sandbox_service.resolve_session_sandbox_async(
                        _sdb,
                        session_id=state["session_id"],
                        agent_id=agent_id,
                        mission_id=state.get("mission_id") or "",
                        execution_config=execution_cfg,
                    )
                finally:
                    await _sdb.close()
            except Exception as exc:  # noqa: BLE001 — sandbox never breaks a run
                logger.warning("Sandbox backend unavailable: %s", exc)
                sandbox_backend = None
            if sandbox_backend is None:
                sandbox_note = "Sandbox unavailable — in-memory file backend"
            else:
                sandbox_note = f"Sandbox backend: {sandbox_backend.id}"
        export_run_started_at: float | None = None
        if sandbox_backend is not None:
            export_run_started_at = time.time()
            # Phase F: see the worker-backend begin above.
            begin_async = getattr(sandbox_backend, "begin_run_export_async", None)
            if callable(begin_async):
                await begin_async(export_run_started_at)
            else:
                begin = getattr(sandbox_backend, "begin_run_export", None)
                if callable(begin):
                    await asyncio.to_thread(begin, export_run_started_at)
        hook_middleware.sandbox_backend = sandbox_backend
        hook_middleware.export_run_started_at = export_run_started_at
        if use_flow:
            flow_hook_middleware.sandbox_backend = hook_middleware.sandbox_backend
            flow_hook_middleware.export_run_started_at = export_run_started_at
        # Worker subagent (agent_lark_worker, B3): compiled LAZILY
        # (phase 2, §C3) — the holder below builds at most once per
        # run, only when something actually needs the worker. The flow
        # branch hands the holder to the subgraph, which resolves it
        # only for a routed flow that lists `task`; the free-form
        # branch resolves it eagerly before building its agent (no
        # flow declaration to key on). Best-effort, never raising —
        # a failed build resolves to (None, ..., note) and the run
        # proceeds without the worker (the flow branch then fails
        # fast with a clear answer instead of letting the model
        # retry `task` — see runtime/subgraph/flow.py).
        # The compiled runnable used to be shared by every flow agent
        # below (via extra_subagents) and by the free-form branch
        # (via definition.subagents); both now go through the holder.
        lazy_worker = _LazyWorkerSubagent(mission, state, context, hook_middleware, registry)
        worker_subagent = None
        worker_backend = None
        worker_export_started_at = None
        worker_note = None
        # The fixed prefix measured against the system-prompt budget —
        # set in each branch below, BEFORE the history block is
        # appended (history is charged to the history bucket, not here).
        # The base prompt + model config are selected once, shared by
        # the free-form agent and the subgraph pilot (which takes the
        # base prompt WITHOUT the plan block — the map is compiled, not
        # prose — and reads the session history from the graph state).
        prompt_for_budget = ""
        version_cfg = None
        if agent_version is not None:
            # Option C: the pinned prompt + model/temperature run the agent.
            # The config (not a built model) is passed down so the model
            # is constructed inside build_deep_agent, where test doubles
            # replace it — the node itself never needs live LLM config
            # just to resolve a version.
            version_cfg = settings.model_copy(
                update={
                    "llm_model": agent_version.model,
                    "llm_temperature": agent_version.temperature,
                    # Per-agent provider (2026-12-08, direct Anthropic):
                    # the version's seeded provider (e.g. "anthropic"
                    # for agent_lark_me) selects the factory path; the
                    # legacy "openai" label maps back to the global
                    # provider in effective_llm_provider. getattr: test
                    # doubles / older version shapes may not carry a
                    # provider attribute yet — missing means global.
                    # NEVER set llm_provider itself here —
                    # resolved_llm_api_base / resolved_llm_api_key
                    # derive from it, so flipping it would re-point
                    # every other agent's base/key.
                    # The flow-router (runtime/subgraph/flow.py) shares
                    # this model_config, so it follows the agent's
                    # provider too — accepted deliberately: the flow
                    # route classifier runs the agent's own model.
                    "agent_llm_provider": getattr(agent_version, "provider", "") or "",
                }
            )
            base_prompt_text = agent_version.prompt_text
        else:
            from runtime.harness.registry import resolve_no_version_system_prompt

            # No-version fallback: the agent class's own fallback
            # prompt (BaseAgent reads the seed YAML, AdminAgent returns
            # its text) — never MLflow (docs/agent-versioning.md).
            base_prompt_text = resolve_no_version_system_prompt(mission.get("agent_id"))
        # The authenticated user, when known (guest API / JWT runs):
        # the agent must know who it is talking to, so it never treats
        # another user's data as this user's. One line in the system
        # prompt reaches every path (free-form, node and flow agents all
        # build from base_prompt_text). Never guest-supplied — it comes
        # from the execution row via run_mission.
        # The line is readable when the user service has a profile for
        # the user (Lark sync: name, contact email, role, Lark open_id
        # — runtime/user_identity.py); otherwise it is the bare id.
        if state.get("user_id"):
            from runtime.user_identity import identity_line

            base_prompt_text = base_prompt_text + "\n\n" + identity_line(state["user_id"])
        # Tracing (docs/sessions.md): the execution/session identity rides
        # in the LangSmith config of the agent invoke (free-form) or the
        # subgraph invoke (pilot) — built once, used by either path.
        from runtime.tracing import build_run_metadata, build_run_tags

        trace_metadata = build_run_metadata(
            state.get("execution_id") or "",
            state.get("mission_id") or "",
            mission.get("agent_id") or None,
            state.get("session_id"),
        )
        trace_tags = build_run_tags(
            state.get("mission_id") or "",
            mission.get("agent_id") or None,
            state.get("session_id"),
        )
        # Context budget (Phương án A): the fixed prefix — system
        # prompt, tool definitions, selected skill texts — measured
        # against its buckets. Advisory only: an overrun is logged and
        # noted on the execution; the run still proceeds (these are
        # pinned config, not run data). The session-history block is
        # measured against its own budget at render time and is NOT
        # part of this check (prompt_for_budget excludes it). The
        # flow path measures the same prefix (minus the plan block —
        # the map is compiled, not prose), so the text computation is
        # shared and each branch only sets its prompt + runs the check.
        from runtime.context_budget import check_prefix_budgets

        tools_text = _tools_prompt_text(tools)
        skills_text = "".join(s.raw for s in (selected_skills or []))
        if use_flow:
            # Direction C: compile the first mapped skill's map into
            # flow agents + one router and run it instead of one
            # free-form agent. The flow agents carry the hook
            # middleware (minus stop_completion) + built-in exclusion
            # (the flow compiler IS the enforcement). The fixed-prefix
            # check runs here too (same call as the free-form path):
            # the flow prompts are the base prompt + tools + skills,
            # so this is a conservative upper bound for the per-flow
            # prompts. History/LTM/retrieval are charged to their own
            # buckets, not this check.
            from runtime.subgraph.flow import build_flow_subgraph, run_flow_subgraph_async

            prompt_for_budget = base_prompt_text
            # A flow agent is handed only its flow's declared tools and
            # the skills' name + description (progressive disclosure —
            # the SKILL.md body is not in the prompt), and the router
            # is handed no tools but its select_flow spec. Charging the
            # whole registry and every SKILL.md body flagged an
            # overrun no LLM call ever carried; measure what the
            # largest flow actually receives.
            from runtime.builtin_tools import BUILTIN_TOOL_NAMES
            from runtime.subgraph.common import tools_for_node
            from runtime.subgraph.flow import derive_flows

            # Built-ins a node lists (task) come from middleware, not
            # the tool list — not looked up here.
            flow_tools_texts = [
                _tools_prompt_text(
                    tools_for_node(tools, [t for t in flow.tools if t not in BUILTIN_TOOL_NAMES])
                )
                for flow in derive_flows(mapped_skills[0].map)
            ]
            if flow_tools_texts:
                tools_text = max(flow_tools_texts, key=len)
            skills_text = "".join(f"{s.name}{s.description}" for s in (selected_skills or []))
            prefix_overruns = check_prefix_budgets(prompt_for_budget, tools_text, skills_text)
            for overrun in prefix_overruns:
                logger.warning("Context budget overrun: %s", overrun)
            subgraph = build_flow_subgraph(
                mapped_skills[0].map,
                tools,
                base_prompt_text,
                model_config=version_cfg,
                middleware=flow_middleware,
                backend=sandbox_backend,
                pipeline_agent=agent_obj,
                skills=skill_sources,
                files=skill_files,
                callbacks=[handler],
                trace_metadata=trace_metadata,
                trace_tags=trace_tags,
                # Flow limits from the run's parsed harness (Plan B
                # step 2 — _run_harness above): absolute caps, so a
                # per-mission override in the mission YAML wins over
                # the shared defaults; defaults equal the old
                # hard-coded values, so omitting them changes nothing.
                max_steps=_run_harness.flow_subgraph.max_steps,
                max_tool_calls_per_flow=(_run_harness.flow_subgraph.max_tool_calls_per_flow),
                max_route_attempts=(_run_harness.flow_subgraph.max_route_attempts),
                # Worker subagent (B3, lazy — phase 2 §C3): the holder
                # rides into the subgraph, which resolves (builds) it
                # only when a routed flow lists `task`. Other flows
                # never pay the compile cost.
                worker_subagent_provider=lazy_worker,
                # Prerequisites recorded in prior turns of this session
                # still count: load_session_history reports them as
                # prior_actions, and the flow cap seeds its satisfied
                # set from them. Resume nodes come from the map itself
                # (``resume: true``) — see runtime/subgraph/flow.py.
                prior_successful_tools=frozenset(
                    (state.get("session_history") or {}).get("prior_actions") or ()
                ),
            )
            outcome = await run_flow_subgraph_async(
                subgraph,
                mission,
                input_data,
                session_history=_history,
                history_block=history_block,
                skill_maps=[s.map for s in mapped_skills],
                trace_metadata=trace_metadata,
                trace_tags=trace_tags,
                session_id=state.get("session_id"),
                execution_id=state.get("execution_id"),
                callbacks=[handler],
                # Phase 3: the runtime's open todos — a flow that lists
                # `task` shows them to the worker (todo block).
                todos=runtime_todos,
            )
        else:
            # Phase 0 (BaseAgent): the agent object owns its definition
            # and the single compile point. Behaviour is unchanged —
            # definition() just carries the values this node already
            # computed. The two branches used to differ only in
            # model_config (pinned version, else the env default).
            system_prompt_text = base_prompt_text
            if plan_block:
                system_prompt_text = system_prompt_text + "\n\n" + plan_block
            prompt_for_budget = system_prompt_text
            if history_block:
                system_prompt_text = system_prompt_text + "\n\n" + history_block
            # Phase 3: the runtime's open todos, so the free-form agent
            # works from the same plan the flow branch shows.
            from runtime.mission_runtime import render_todo_block

            _todo_block = render_todo_block(runtime_todos)
            if _todo_block:
                system_prompt_text = system_prompt_text + "\n\n" + _todo_block
            # agent_obj was resolved above (shared with the flow branch
            # and carried in the context for the registry's scope
            # policy); the definition is built from it here.
            # Free-form has no flow declaration to key laziness on, so
            # the worker builds eagerly here — same behaviour as
            # before phase 2, through the same holder (a second
            # resolve elsewhere in the run is a cache hit).
            (
                worker_subagent,
                worker_backend,
                worker_export_started_at,
                worker_note,
            ) = await lazy_worker.resolve()
            definition = agent_obj.definition(
                tools=tools,
                instructions=system_prompt_text,
                skills=skill_sources,
                model_config=version_cfg if agent_version is not None else None,
                middleware=middleware,
                backend=sandbox_backend,
                # Worker subagent (B3): forwarded to build_deep_agent
                # as extra_subagents by compile() (only when set).
                subagents=[worker_subagent] if worker_subagent else None,
            )
            # Fixed prefix (see the shared computation above):
            # prompt_for_budget was set by whichever branch ran.
            prefix_overruns = check_prefix_budgets(prompt_for_budget, tools_text, skills_text)
            for overrun in prefix_overruns:
                logger.warning("Context budget overrun: %s", overrun)
            run_kwargs: dict = {"callbacks": [handler], "files": skill_files}
            if mapped_skills:
                run_kwargs["skill_maps"] = [s.map for s in mapped_skills]
            run_kwargs["trace_metadata"] = trace_metadata
            run_kwargs["trace_tags"] = trace_tags

            # Doubles predating skill_maps / trace kwargs (older tests, eval
            # mocks) don't accept them — retry without each unknown kwarg;
            # the run proceeds, just without a plan trace / trace metadata.
            # Any other TypeError is a real bug and is re-raised. Each retry
            # strips at least one kwarg, so the loop always terminates.
            # Resume kwargs are never stripped: dropping a resume decision
            # would re-run the agent instead of resuming it.
            async def _invoke_agent(_agent, _kwargs):
                while True:
                    try:
                        return await run_deep_agent_async(_agent, mission, input_data, **_kwargs)
                    except TypeError as exc:
                        msg = str(exc)
                        if "unexpected keyword argument 'skill_maps'" in msg:
                            _kwargs.pop("skill_maps", None)
                        elif "unexpected keyword argument 'trace_metadata'" in msg:
                            _kwargs.pop("trace_metadata", None)
                            _kwargs.pop("trace_tags", None)
                        elif "unexpected keyword argument 'trace_tags'" in msg:
                            _kwargs.pop("trace_tags", None)
                        else:
                            raise

            # New build kwargs are only added when configured, so older
            # build_deep_agent doubles (fixed signatures) keep working
            # on the common path — see BaseAgent.compile, which enforces
            # this for every kwarg.
            if response_format is not None:
                definition.response_format = response_format
            if interrupt_cfg is None:
                agent = agent_obj.compile(definition, build_fn=build_deep_agent)
                outcome = await _invoke_agent(agent, run_kwargs)
            else:
                # Human-in-the-loop (docs/interrupt.md): the agent is
                # built with a checkpointer and a stable thread id; a
                # gated tool call pauses the deep agent, this node turns
                # the pause into a mission-graph interrupt, and the
                # resume re-builds the agent and continues it with the
                # human's decision. The checkpointer context only spans
                # each build+invoke pair — the checkpoints live in the
                # saver, so closing it across the pause is safe. A run
                # that keeps hitting gated calls pauses again, up to
                # harness.flow_subgraph.max_interrupts_per_run times
                # (default 10 — the old MAX_INTERRUPTS_PER_RUN). The new
                # kwargs are only
                # added when interrupt_on is configured, so older
                # build_deep_agent doubles (fixed signatures) keep
                # working on the common path.
                definition.interrupt_on = interrupt_cfg
                from langgraph.types import interrupt as graph_interrupt

                from runtime.interrupt import (
                    ALLOWED_DECISIONS,
                    agent_thread_id,
                    interrupt_checkpointer_async,
                    interrupt_payload,
                )

                thread_id = agent_thread_id(state.get("execution_id") or "", runtime_thread_id)
                run_kwargs["checkpointer_thread_id"] = thread_id
                async with interrupt_checkpointer_async() as agent_cp:
                    if agent_cp is None:
                        return {
                            "errors": [
                                "execution.interrupt_on requires a "
                                "checkpointer: set CHECKPOINT_ENABLED=true "
                                "and install the postgres-checkpoint extra "
                                "(or run in dev)"
                            ]
                        }
                    definition.checkpointer = agent_cp
                    agent = agent_obj.compile(definition, build_fn=build_deep_agent)
                    outcome = await _invoke_agent(agent, run_kwargs)
                pauses = 0
                max_interrupts = _run_harness.flow_subgraph.max_interrupts_per_run
                while outcome.get("interrupted"):
                    pauses += 1
                    if pauses > max_interrupts:
                        return {
                            "errors": [
                                "Too many human-in-the-loop pauses "
                                f"({max_interrupts}); refusing to "
                                "pause again"
                            ]
                        }
                    payload = interrupt_payload(outcome.get("interrupt_requests") or [])
                    # Sync interrupt() in an async node: langgraph 1.2.20
                    # has no ainterrupt — interrupt() raises GraphInterrupt
                    # (or returns the resume value) via contextvars, with
                    # no await involved, so it works as-is here.
                    decision = graph_interrupt(payload)
                    if decision not in ALLOWED_DECISIONS:
                        return {
                            "errors": [
                                f"Invalid resume decision {decision!r}; "
                                f"expected one of {list(ALLOWED_DECISIONS)}"
                            ]
                        }
                    async with interrupt_checkpointer_async() as agent_cp:
                        if agent_cp is None:
                            return {
                                "errors": [
                                    "execution.interrupt_on requires a "
                                    "checkpointer: set CHECKPOINT_ENABLED=true "
                                    "and install the postgres-checkpoint extra "
                                    "(or run in dev)"
                                ]
                            }
                        definition.checkpointer = agent_cp
                        agent = agent_obj.compile(definition, build_fn=build_deep_agent)
                        resume_kwargs = dict(run_kwargs)
                        resume_kwargs["resume_decision"] = decision
                        resume_kwargs["resume_request_count"] = len(payload["requests"])
                        outcome = await _invoke_agent(agent, resume_kwargs)
        # Phase 2 lazy worker (§C3): the flow branch may have resolved
        # the holder inside the subgraph (only when a `task` flow ran);
        # the free-form branch resolved it above. Read the cached
        # outcome here so the notes + file export below see the same
        # values either way. A run whose flows never needed the worker
        # has backend None / note None — no worker line in the notes,
        # which is the point of lazy compile.
        worker_backend = lazy_worker.backend
        worker_export_started_at = lazy_worker.export_started_at
        worker_note = lazy_worker.note
        notes = [f"Deep agent: {outcome.get('summary', '')}"] if outcome.get("summary") else []
        if version_note and version_note not in (state.get("notes") or []):
            notes.append(version_note)
        # Sandbox backend (docs/sandbox.md): one line saying which
        # backend ran — the sandbox id, or that the run fell back to
        # the in-memory backend because no sandbox was available.
        if sandbox_note:
            notes.append(sandbox_note)
        # Worker subagent (B3): one line saying whether the worker
        # was available and which backend it ran on (or why not).
        if worker_note:
            notes.append(worker_note)
        # Option B session history: one line saying how many prior
        # turns the agent was shown (the turns themselves are in the
        # system prompt, not in the result). Counts are the turns
        # actually shown after the per-agent cap, not the loaded ones.
        if _shown_turns:
            _history_note = f"Session history: {len(_shown_turns)} prior turn(s)"
            if _shown_omitted:
                _history_note += f" ({_shown_omitted} earlier omitted)"
            notes.append(_history_note)
        # Plan trace (Option C): deterministic audit of the run against
        # each map — visited nodes, skipped nodes, tools outside the map.
        plan_trace = outcome.get("plan_trace") or {}
        for skill_name, trace in plan_trace.items():
            notes.append(plan_trace_note(skill_name, trace))
        # Surface hook interventions in the state: one compact line in
        # notes plus the full per-dispatch record in hook_events, so a
        # run that was denied/feedbacked/continued is explainable from
        # the execution result alone (no DB lookup needed).
        hook_events = hook_middleware.events
        denied = sum(1 for e in hook_events for a in e["decisions"] if a == "deny")
        feedbacks = sum(1 for e in hook_events for a in e["decisions"] if a == "feedback")
        continued = hook_middleware.continues
        if denied or feedbacks or continued:
            notes.append(
                "Hooks intervened: "
                + ", ".join(
                    part
                    for part in [
                        f"{denied} tool call(s) denied" if denied else "",
                        f"{feedbacks} feedback(s) injected" if feedbacks else "",
                        f"{continued} extra turn(s) forced" if continued else "",
                    ]
                    if part
                )
            )
        # Context budget notes: fixed-prefix overruns (advisory) and any
        # history trimming the middleware performed before model calls.
        if prefix_overruns:
            notes.append("Context budget: " + "; ".join(prefix_overruns))
        if hook_middleware.trimmed_messages:
            notes.append(
                f"Context budget: trimmed {hook_middleware.trimmed_messages} "
                f"message(s) (~{hook_middleware.trimmed_tokens} tokens) "
                "to fit the history budget"
            )
        # Phase 3 (mission-runtime todos): persist the agent's final
        # todo list to the runtime's DB table. The F11 gate lives in
        # the service: non-setup proposals become pending_approval +
        # a Lark card, never active rows. Best-effort — a DB failure
        # leaves the in-memory list in the result but changes no rows.
        # The open list after the sync is the surviving plan: it goes
        # into result["todos"] below and into the returned state, so
        # the next execution loads it from the DB.
        persisted_todos: list = list(runtime_todos)
        if runtime_id:
            try:
                from app.services import mission_runtime_service as _mr_service

                _sync_summary = await _mr_service.sync_todos_from_agent_async(
                    runtime_id,
                    outcome.get("todos"),
                    execution_id=state.get("execution_id"),
                    chat_id=input_data.get("chat_id") if isinstance(input_data, dict) else None,
                )
                _row_after, _open_after = await _mr_service.get_runtime_with_open_todos_async(
                    state.get("mission_id") or "",
                    state.get("session_id") or "",
                )
                if _row_after is not None:
                    persisted_todos = list(_open_after)
                _pending = _sync_summary.get("pending_approval") or []
                if _pending:
                    notes.append(
                        "Todo chờ phê duyệt: "
                        f"{len(_pending)} việc "
                        f"(đã gửi {_sync_summary.get('cards_sent', 0)} card)"
                    )
            except Exception as exc:  # noqa: BLE001 — todo persist never breaks a run
                logger.warning("Mission runtime todo persist failed: %s", exc)
        # Fill the mission's declared output-schema keys from the agent
        # outcome so an autonomous run can validate (Option A, tran
        # 2026-11-11). The result MERGES with the capability subgraph's
        # result instead of overwriting it: on hybrid escalation the
        # capability path's root_causes/recommendations survive when
        # the agent provides none. Keys the outcome cannot fill
        # directly are mapped from the evidence, never invented:
        # root_causes come from substantive evidence items (same
        # fallback as the capability path), recommendations quote
        # actionable sentences from the agent's own summary, or a
        # single honest generic item when there are none.
        result: dict = dict(state.get("result") or {})
        required_keys = list((mission.get("output_schema") or {}).get("properties", {}).keys())
        summary = outcome.get("summary", "")
        if "answer" in required_keys:
            result["answer"] = summary
        if "summary" in required_keys:
            result["summary"] = summary
        if "actions_taken" in required_keys:
            result["actions_taken"] = outcome.get("actions_taken") or []
        if "evidence" in required_keys:
            result["evidence"] = list(state.get("evidence") or []) or (
                outcome.get("evidence") or []
            )
        all_evidence = list(state.get("evidence") or []) + list(outcome.get("evidence") or [])
        if "root_causes" in required_keys and not result.get("root_causes"):
            result["root_causes"] = _root_causes_from_evidence(all_evidence)
        if "recommendations" in required_keys and not result.get("recommendations"):
            result["recommendations"] = _recommendations_from_summary(summary)
        if "files" in required_keys:
            # Direct return (tran 2026-11-19): the agent's report files
            # are downloaded from its session sandbox and inlined into
            # the result, so the user gets them through the result API.
            # Only missions declaring `files` pay for this; a missing
            # sandbox (fallback backend) exports nothing — the
            # "Sandbox unavailable" note above already says why.
            # Phase F: async export (async sandbox twin; the
            # sync twin stays for sync callers / tests).
            from runtime.sandbox.export import export_output_files_async

            exported, export_notes = await export_output_files_async(
                sandbox_backend,
                run_started_at=export_run_started_at,
            )
            # Worker subagent (B3): the worker's own sandbox may hold
            # files the calling agent never wrote (its output/ is a
            # different backend). Export those too and merge, so the
            # worker's files land in result["files"] like the
            # caller's — deduped by sandbox path.
            if worker_backend is not None:
                worker_exported, worker_export_notes = await export_output_files_async(
                    worker_backend,
                    run_started_at=worker_export_started_at,
                )
                seen_paths = {e.get("path") for e in exported if isinstance(e, dict)}
                exported = [
                    *exported,
                    *(
                        e
                        for e in worker_exported
                        if not (isinstance(e, dict) and e.get("path") in seen_paths)
                    ),
                ]
                export_notes = [*export_notes, *worker_export_notes]
            result["files"] = exported
            notes.extend(export_notes)
            warnings = build_export_result_warnings(exported, export_notes)
            if warnings is not None:
                result["export_warnings"] = warnings
        # Structured final output (docs/agent-definition.md): keys the
        # agent returned under the declared response_format are already
        # schema-shaped, so they win over the prose-derived mappings
        # above.
        structured = outcome.get("structured_response")
        if isinstance(structured, dict):
            for key in required_keys:
                if key in structured:
                    result[key] = structured[key]
        tool_failures = outcome.get("errors") or []
        # Phase 3: the surviving plan rides in the result too (extra
        # keys are ignored by validate_results), so the execution
        # output itself carries the todos the next run continues from.
        result["todos"] = persisted_todos
        graph_errors = _execution_diagnostic_errors(tool_failures)
        if tool_failures:
            # Business-level tool refusals (a delete refused, a cancel
            # on a finished execution) are outcomes the agent handled
            # by design — they stay visible in the result even when
            # the run SUCCEEDs, instead of failing validation via
            # state errors. The structured list is authoritative over
            # the model's prose summary, which is not rewritten.
            result["tool_failures"] = list(tool_failures)
            notes.append("Tool failures reported: " + "; ".join(tool_failures))
        if plan_trace:
            # Additive only: validate_results checks the declared
            # output-schema keys and ignores extra keys.
            result["plan_trace"] = plan_trace
        from runtime.guest_result import apply_guest_result_to_state
        from runtime.subgraph.flow import append_unique_errors as _dedupe_errors

        merged_evidence = list(state.get("evidence") or []) + list(outcome.get("evidence") or [])
        result, merged_evidence = apply_guest_result_to_state(
            result,
            merged_evidence,
            execution_input=input_data,
            session_id=state.get("session_id"),
        )
        diag_errors: list[str] = []
        _dedupe_errors(diag_errors, list(graph_errors))
        # Phase 4 (work state, B3 cách (ii)): persist this run's
        # leftovers — the durable output artifacts (MinIO files from
        # result["files"], inline-only content is skipped) + the
        # outcome summary — into the runtime row, so the next
        # execution loads them as the work-state block above. Runs
        # after the file export, because that is what produces the
        # durable artifact pointers. Best-effort like the todo sync.
        if runtime_id:
            try:
                from app.services import mission_runtime_service as _mr_service

                await _mr_service.save_work_state_async(
                    runtime_id,
                    artifacts=list(result.get("files") or []),
                    last_outcome=outcome.get("summary") or "",
                    last_execution_id=state.get("execution_id") or "",
                )
            except Exception as exc:  # noqa: BLE001 — work-state persist never breaks a run
                logger.warning("Mission runtime work-state persist failed: %s", exc)
        return {
            "evidence": merged_evidence if merged_evidence else (outcome.get("evidence") or []),
            "result": result,
            "notes": notes,
            "errors": diag_errors,
            "agent_version": agent_version.version if agent_version is not None else None,
            "agent_version_drift": agent_version_drift,
            "hook_events": hook_events,
            # Phase 3: the runtime row + surviving plan, for the next
            # execution in this session.
            "mission_runtime_id": runtime_id,
            "todos": persisted_todos,
        }
    except GraphInterrupt:
        # Human-in-the-loop pause (docs/interrupt.md): the graph must
        # see this, not the error path — re-raise so LangGraph can
        # checkpoint the pause and return __interrupt__ to run_mission.
        raise
    except Exception as exc:  # noqa: BLE001 — model/package problems are state
        if is_observability_transport_error(exc):
            logger.warning("Deep agent observability failed (ignored): %s", exc)
            return {
                "evidence": [],
                "result": dict(state.get("result") or {}),
                "notes": state.get("notes") or [],
                "errors": [],
            }
        from runtime.execution_diagnostics import classify_agent_failure

        diagnostic = classify_agent_failure(exc)
        logger.warning("Deep agent failed (%s): %s", diagnostic.category, exc)
        return {"errors": [diagnostic.to_json()]}


def _root_causes_from_evidence(evidence: list | None) -> list[str]:
    """One root-cause line per substantive evidence item.

    The line is the item's own summary, which already cites its
    source (fault code/title, document title, relation). Only real
    findings count — "error"/"empty"/"summary" items are not causes.
    With no substantive evidence the honest fallback is the same one
    the capability path uses. Nothing is invented here.
    """
    causes = [
        str((item or {}).get("summary") or "").strip()
        for item in (evidence or [])
        if (item or {}).get("kind") in _SUBSTANTIVE_EVIDENCE_KINDS
        and str((item or {}).get("summary") or "").strip()
    ]
    return causes[:5] if causes else ["unknown — insufficient evidence"]


# Words that mark a summary sentence as an action the agent itself
# proposed (used only to quote the agent's own words — never to
# invent a specific action).
_ACTIONABLE_WORDS = (
    "recommend",
    "should",
    "must",
    "need to",
    "replace",
    "repair",
    "schedule",
    "inspect",
    "monitor",
    "investigate",
    "fix",
)


def _recommendations_from_summary(summary: str) -> list[str]:
    """Actionable sentences from the agent's own summary (max 3).

    A sentence only qualifies when it reads as an action (see
    ``_ACTIONABLE_WORDS``) — the returned text is quoted verbatim
    from the summary. With no actionable sentence, a single honest
    generic item is returned instead of an invented specific action.
    """
    actions: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", summary or ""):
        text = sentence.strip()
        if not text:
            continue
        if any(word in text.lower() for word in _ACTIONABLE_WORDS):
            actions.append(text)
        if len(actions) >= 3:
            break
    return actions or ["Investigate the listed causes with the available evidence"]


def _grounding_tokens(text: str) -> set[str]:
    """Distinctive words of a root-cause claim (len >= 4)."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4}


def _is_grounded(cause: str, evidence: list) -> bool:
    """True when a root cause is supported by at least one evidence item:
    it shares a distinctive token with an evidence summary, or an
    evidence item's id appears in it. The honest "unknown — insufficient
    evidence" fallback is not a claim, so it counts as grounded. A cause
    with no checkable tokens (e.g. a bare code) is not punished."""
    lowered = cause.strip().lower()
    if lowered.startswith("unknown"):
        return True
    tokens = _grounding_tokens(cause)
    for item in evidence:
        summary = str((item or {}).get("summary") or "").lower()
        if tokens and any(token in summary for token in tokens):
            return True
        item_id = str(((item or {}).get("data") or {}).get("id") or "")
        if item_id and item_id in cause:
            return True
    return not tokens


def _allowed_tool_names(
    mission: dict,
    *,
    sandbox_enabled: bool = False,
    harness: MissionHarness | None = None,
) -> set[str] | None:
    """Tool names this mission's capabilities allow (None = cannot tell,
    e.g. the tool modules failed to import — the trace check is then
    skipped instead of flagging everything).

    ``harness`` is the run's already-resolved model when the caller
    has it; without one the helper loads it (cached per mission) —
    the validate node has no resolved model to pass, so it relies on
    that cached load (0 extra parses in-run)."""
    try:
        import runtime.tools  # noqa: F401 — registers built-in tools
        from runtime.deep_agent import allowed_builtin_tool_names
        from runtime.tools.registry import registry
    except Exception:  # noqa: BLE001 — validation must never crash
        return None
    allowed = {
        e.name
        for e in registry.list_for_context({"capabilities": mission.get("capabilities") or []})
    }
    allowed |= allowed_builtin_tool_names(
        mission.get("mission_id"),
        mission.get("execution") or {},
        sandbox_enabled=sandbox_enabled,
        harness=harness,
    )
    return allowed


def _execution_diagnostic_errors(errors: list[str] | None) -> list[str]:
    """Graph / router failures that belong in validation errors.

    Tool-outcome lines (``Tool '…' reported failure``) stay in
    ``result.tool_failures`` only — they are agent-handled refusals,
    not missing-evidence failures.
    """
    if not errors:
        return []
    out: list[str] = []
    for line in errors:
        if line.startswith("Tool '") and " reported failure" in line:
            continue
        out.append(line)
    return filter_observability_errors(out)


def _errors_explain_empty_evidence(errors: list[str]) -> bool:
    """True when existing errors already explain why evidence is empty."""
    from runtime.execution_diagnostics import diagnostic_explains_empty_evidence

    if diagnostic_explains_empty_evidence(errors):
        return True
    diag = _execution_diagnostic_errors(errors)
    if not diag:
        return False
    markers = (
        "Router ",
        "Plan step cap",
        "Tool-call budget",
        "Turn ended without",
        "Turn completed flows",
        "ending turn",
    )
    return any(any(m in line for m in markers) for line in diag)


def build_export_result_warnings(exported: list, export_notes: list[str]) -> list[str] | None:
    """``result.export_warnings`` payload from export notes + file count."""
    warns = [n for n in export_notes if n.startswith("Export:")]
    if warns:
        return warns
    if not exported:
        return ["Export: output schema requires files but none were exported"]
    return None


async def validate_results(state: MissionState) -> dict:
    """Check evidence, output schema and success criteria.

    Phase D note: the guest-scope DB read (``aget_bound_guest_id``)
    is async now; the rest is pure computation.

    Layer 5 (prompt-injection defense) adds three checks that FLAG but
    never fail a run — flags live in result["validation_flags"] and mark
    the execution for review:
    - grounding: each root_causes item must be supported by some
      collected evidence; ungrounded causes move to
      result["ungrounded_root_causes"] and never reach the official
      report.
    - tool trace: actions_taken must be a subset of the tools this
      mission's capabilities allow.
    - detection: evidence/root-cause text matching instruction-like
      patterns (Layer 6) is flagged with the matched signal.

    Layer 3 (tran 2026-11-13) FAILS the run instead of flagging: when
    collected evidence names data outside the execution's scope — an
    asset_id other than the input's, or a guest other than the
    session's bound guest — the run is FAILED. Reads stay open, but
    out-of-scope data must not reach the result.
    """
    errors = list(state.get("errors") or [])
    from runtime.subgraph.flow import append_unique_errors

    if state.get("status") == "INTERRUPTED":
        # A run paused on interrupt_on (docs/interrupt.md): nothing to
        # validate yet — the agent stopped before a gated tool call.
        return {"result": dict(state.get("result") or {}), "status": "INTERRUPTED"}
    deduped_errors: list[str] = []
    append_unique_errors(deduped_errors, errors)
    errors = deduped_errors
    evidence = state.get("evidence") or []
    result = dict(state.get("result") or {})
    mission = state.get("mission") or {}
    required_keys = list((mission.get("output_schema") or {}).get("properties", {}).keys())

    if not evidence and not _errors_explain_empty_evidence(errors):
        errors.append("No evidence collected")
    if "evidence" not in result:
        result["evidence"] = evidence
    missing_keys = [k for k in required_keys if k not in result]
    if missing_keys:
        errors.append(f"Result missing output-schema keys: {missing_keys}")

    flags: list[dict] = list(result.get("validation_flags") or [])
    causes = result.get("root_causes")
    if isinstance(causes, list) and causes:
        grounded = [c for c in causes if _is_grounded(str(c), evidence)]
        ungrounded = [c for c in causes if not _is_grounded(str(c), evidence)]
        if ungrounded:
            result["root_causes"] = grounded
            result["ungrounded_root_causes"] = ungrounded
            for cause in ungrounded:
                flags.append({"type": "ungrounded_root_cause", "cause": str(cause)[:200]})
    actions = result.get("actions_taken")
    if isinstance(actions, list) and actions:
        sandbox_cfg = bool((mission.get("execution") or {}).get("sandbox"))
        allowed = _allowed_tool_names(mission, sandbox_enabled=sandbox_cfg)
        if allowed is not None:
            for name in actions:
                if name not in allowed:
                    flags.append({"type": "tool_outside_allowed_list", "tool": str(name)})
    for item in evidence:
        text = (
            str((item or {}).get("summary") or "")
            + "\n"
            + json.dumps((item or {}).get("data") or {}, ensure_ascii=False, default=str)[:8000]
        )
        for signal in detect_injection_signals(text):
            flag = {
                "type": "injection_signal",
                "signal": signal,
                "source": str((item or {}).get("source") or ""),
            }
            if flag not in flags:
                flags.append(flag)
    for cause in (result.get("root_causes") or []) + (result.get("ungrounded_root_causes") or []):
        for signal in detect_injection_signals(str(cause)):
            flag = {
                "type": "injection_signal",
                "signal": signal,
                "source": "root_causes",
            }
            if flag not in flags:
                flags.append(flag)
    # Layer 3: out-of-scope evidence FAILS the run (tran 2026-11-13).
    # Only the evidence *data* is checked, never the prose answer.
    # A missing scope key means "no check" (hotel has no asset_id;
    # a session with no bound guest has no guest check).
    scope_asset = (state.get("input") or {}).get("asset_id")
    scope_guest = None
    session_id = state.get("session_id") or ""
    if session_id:
        try:
            from runtime.scope import SCOPE_UNKNOWN, aget_bound_guest_id

            scope_guest = await aget_bound_guest_id(session_id)
            if scope_guest is SCOPE_UNKNOWN:
                # Store failure: no guest check (same as unbound) — a
                # store outage must not fail validation outright.
                scope_guest = None
        except Exception:  # noqa: BLE001 — no binding means no guest check
            scope_guest = None
    try:
        from runtime.scope import scope_violations_in_evidence

        violations = scope_violations_in_evidence(evidence, scope_asset, scope_guest)
    except Exception:  # noqa: BLE001 — the scope check never breaks validation
        violations = []
    for violation in violations:
        flags.append(violation)
        errors.append(
            f"Evidence outside execution scope: {violation['type']} "
            f"({violation.get('asset_id') or violation.get('guest_id')})"
        )
    if flags:
        result["validation_flags"] = flags
    if errors:
        return {"result": result, "status": "FAILED", "errors": errors}
    return {"result": result, "status": "SUCCEEDED"}


# --- Routing ---
def route_after_understand(state: MissionState) -> str:
    mode = state.get("mode", "hybrid")
    if mode == "autonomous":
        return "deep_agent"
    return "capability"  # deterministic and hybrid both start with capability


def route_after_capability(state: MissionState) -> str:
    mode = state.get("mode", "hybrid")
    substantive = _substantive_evidence_count(state.get("evidence"))
    if mode == "hybrid" and substantive < MIN_EVIDENCE_FOR_HYBRID:
        return "deep_agent"
    return "validate"


def build_mission_graph(checkpointer=None):
    """Compile the Mission Graph. Pass a checkpointer for persistent state
    (see get_checkpointer); without one the graph is stateless per run."""
    graph = StateGraph(MissionState)
    graph.add_node("understand", understand_mission)
    graph.add_node("capability", capability_node)
    graph.add_node("deep_agent", deep_agent_node)
    graph.add_node("validate", validate_results)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        route_after_understand,
        {"capability": "capability", "deep_agent": "deep_agent"},
    )
    graph.add_conditional_edges(
        "capability", route_after_capability, {"deep_agent": "deep_agent", "validate": "validate"}
    )
    graph.add_edge("deep_agent", "validate")
    graph.add_edge("validate", END)
    return graph.compile(checkpointer=checkpointer)


# Module-level compiled graph — the entry point for `langgraph dev`
# (see langgraph.json) and the default graph the worker runs. Building it
# is pure graph construction: no LLM call, no DB access, no checkpoint.
mission_graph = build_mission_graph()


def _to_libpq_dsn(url: str) -> str:
    """Convert a SQLAlchemy postgres URL to a libpq DSN.

    ``PostgresSaver.from_conn_string`` expects a libpq connection
    string (``postgresql://...``), but ``settings.database_url`` is a
    SQLAlchemy URL (``postgresql+psycopg://...``) — passing it through
    verbatim fails at parse time with ``missing "=" after
    "postgresql+psycopg://..."`` and the graph silently runs
    stateless. Strip the driver (``postgresql+psycopg`` ->
    ``postgresql``) via ``sqlalchemy.make_url``; already-plain
    ``postgresql://`` URLs and non-postgres URLs pass through
    untouched. Best-effort: any parse/import problem returns the
    original URL and the caller's warning path reports the failure.
    """
    try:
        from sqlalchemy.engine import make_url

        parsed = make_url(url)
        if parsed.drivername.startswith("postgresql+"):
            return parsed.set(drivername="postgresql").render_as_string(hide_password=False)
    except Exception:  # noqa: BLE001 — fall back to the original URL
        logger.debug("Could not convert database URL to a libpq DSN: %r", url)
    return url


_CHECKPOINTER_SETUP_LOCK = threading.Lock()
_checkpointer_setup_done = False
# Async twin of the lock above, for the async setup path: an
# asyncio.Lock must never be held across a sync call and a
# threading.Lock must never be awaited on — each path guards the
# shared `_checkpointer_setup_done` flag with its own lock. Setup is
# idempotent (migrations), so a sync+async setup racing in one
# process would only repeat the migration, never corrupt it.
_CHECKPOINTER_SETUP_ALOCK = asyncio.Lock()


@contextlib.contextmanager
def get_checkpointer():
    """Postgres checkpointer (optional, off by default), as a context manager.

    Needs CHECKPOINT_ENABLED=true and the `postgres-checkpoint` extra.
    Yields None when unavailable — the graph then runs without persistent
    checkpoints.

    In langgraph-checkpoint-postgres >= 3, `PostgresSaver.from_conn_string`
    is itself a context manager: the saver is only usable while that
    context is open, so callers must hold this context for the whole graph
    run (see run_mission). Entering it opens the connection and `setup()`
    creates the checkpoint tables.
    """
    global _checkpointer_setup_done
    if not settings.checkpoint_enabled:
        yield None
        return
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
    except ImportError:
        try:
            from langgraph_checkpoint_postgres import PostgresSaver
        except ImportError:
            logger.warning("Postgres checkpointer package not installed; running without it.")
            yield None
            return
    try:
        with PostgresSaver.from_conn_string(_to_libpq_dsn(settings.database_url)) as checkpointer:
            # setup() runs CREATE INDEX CONCURRENTLY, which waits for
            # every older transaction and cannot run concurrently with
            # itself. Set the schema up once per process (under a lock)
            # instead of on every run: concurrent executions would
            # otherwise race and block each other on the index lock.
            if not _checkpointer_setup_done:
                try:
                    with _CHECKPOINTER_SETUP_LOCK:
                        if not _checkpointer_setup_done:
                            checkpointer.setup()
                            _checkpointer_setup_done = True
                except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort
                    logger.warning("Could not set up Postgres checkpointer: %s", exc)
                    yield None
                    return
            yield checkpointer
    except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort
        logger.warning("Could not set up Postgres checkpointer: %s", exc)
        yield None


@contextlib.asynccontextmanager
async def get_checkpointer_async():
    """Async twin of :func:`get_checkpointer` (Phase G, R5(a)).

    Yields an ``AsyncPostgresSaver`` (``langgraph-checkpoint-postgres``)
    when ``CHECKPOINT_ENABLED=true`` and the package is installed, else
    None — identical to the sync twin's contract, including the
    best-effort warning paths. The sync ``PostgresSaver`` must NOT be
    used on the async path: its ``aput``/``aget_tuple`` are the base
    class's ``NotImplementedError`` stubs, so a graph run under
    ``ainvoke`` would fail on the first checkpoint write.

    ``AsyncPostgresSaver.setup()`` is async (unlike the sync saver's)
    and runs the same once-per-process migration under the async lock.
    """
    global _checkpointer_setup_done
    if not settings.checkpoint_enabled:
        yield None
        return
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError:
        try:
            from langgraph_checkpoint_postgres.aio import AsyncPostgresSaver
        except ImportError:
            logger.warning("Postgres checkpointer package not installed; running without it.")
            yield None
            return
    try:
        async with AsyncPostgresSaver.from_conn_string(
            _to_libpq_dsn(settings.database_url)
        ) as checkpointer:
            # setup() runs CREATE INDEX CONCURRENTLY — same once-per-
            # process guard as the sync twin (see its comment).
            if not _checkpointer_setup_done:
                try:
                    async with _CHECKPOINTER_SETUP_ALOCK:
                        if not _checkpointer_setup_done:
                            await checkpointer.setup()
                            _checkpointer_setup_done = True
                except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort
                    logger.warning("Could not set up Postgres checkpointer: %s", exc)
                    yield None
                    return
            yield checkpointer
    except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort
        logger.warning("Could not set up Postgres checkpointer: %s", exc)
        yield None


@contextlib.asynccontextmanager
async def _mission_checkpointer_async(for_interrupt: bool):
    """Checkpointer for one :func:`run_mission_async` call (Phase G, R5(a)).

    Interrupt runs prefer the async Postgres saver when enabled (the
    mission graph resumes via ``ainvoke``); when it yields None the
    async ``interrupt_checkpointer_async`` fallback applies (InMemorySaver
    in dev/test, so pause/resume still works there). Plain runs with the
    flag off consult the sync :func:`get_checkpointer` — in production
    it yields None immediately (no I/O), and test doubles patching
    that name keep working. With the flag on, only the async saver is
    used: consulting the sync one first would open a second (sync)
    Postgres connection for a saver the async graph cannot write to.

    (The sync ``_mission_checkpointer`` twin was removed in Phase G:
    its only caller was ``run_mission_async``.)
    """
    if for_interrupt:
        async with get_checkpointer_async() as checkpointer:
            if checkpointer is not None:
                yield checkpointer
                return
        from runtime.interrupt import interrupt_checkpointer_async

        async with interrupt_checkpointer_async() as checkpointer:
            yield checkpointer
        return
    if not settings.checkpoint_enabled:
        with get_checkpointer() as checkpointer:
            yield checkpointer
        return
    async with get_checkpointer_async() as checkpointer:
        yield checkpointer


async def _graph_ainvoke(graph, graph_input, *, config: dict):
    """Invoke a mission graph, async when it has ``ainvoke``.

    Real CompiledGraphs always have ``ainvoke``; a sync-only test
    double (``_FakeGraph`` with only ``invoke``) runs off-loop.
    """
    ainvoke = getattr(graph, "ainvoke", None)
    if ainvoke is not None:
        return await ainvoke(graph_input, config=config)
    return await asyncio.to_thread(graph.invoke, graph_input, config)


async def run_mission_async(
    mission: dict,
    input_data: dict,
    execution_id: str,
    session_history: dict | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    resume_decision: str | None = None,
    mission_runtime_thread_id: str | None = None,
) -> dict:
    """Run one execution through the Mission Graph and return final state.

    Async core (Phase B): the graph runs via ``graph.ainvoke`` and the
    four nodes are async. The sync :func:`run_mission` wrapper below
    exists for the 33 non-worker callers (seeds/scripts/lark_frame —
    R8); only the Celery worker calls this directly (via
    ``asyncio.run``).

    Reuses the module-level compiled `mission_graph` unless a Postgres
    checkpointer is enabled (then a graph is built with it).

    ``session_history`` is the Option B history dict from
    ``session_service.load_session_history`` ({"turns", "omitted",
    "total_prior"}) — None means no history, and the run behaves
    exactly as before (fresh session, or callers that pass nothing).

    ``user_id`` is the authenticated user (JWT "sub", or None for
    service-key / schedule / admin dispatch). It rides in the state so
    deep_agent_node can tell the agent who is talking to it.

    ``resume_decision`` resumes a run paused on ``interrupt_on``
    (docs/interrupt.md): "approve" or "reject". The mission graph is
    resumed with ``Command(resume=decision)`` on the same thread, so
    the node continues after its ``interrupt()`` call and resumes the
    deep agent with the decision. Requires a checkpoint to resume
    from; anything else raises instead of starting a fresh run.

    ``mission_runtime_thread_id`` (phase 4, F8) is the runtime's
    per-session thread (``{session_id}:{mission_id}`` for generation
    1, ``:g{n}`` after) — the worker resolves the DB row before the
    run and passes it. When it is None, the thread falls back to the
    slim runtime record in ``input_data`` or the generation-1 thread
    derived from (session_id, mission_id). The per-execution thread
    (``thread_id = execution_id``) is gone: two executions in one
    runtime share one thread, so graph state survives across
    executions. Resume caveat: a resume reads the runtime thread's
    LATEST checkpoint, so it must happen before the next execution in
    the same runtime runs — otherwise the checkpoint may belong to a
    later run (see docs/mission-runtime.md, pha 4).
    """

    # Human-in-the-loop (docs/interrupt.md): a mission that gates
    # tools needs a checkpointer for the pause/resume to work at all.
    # Fail fast here, before any tool runs, rather than discovering
    # it mid-run inside deep_agent_node.
    from runtime.interrupt import (
        ALLOWED_DECISIONS,
        INTERRUPTED,
        extract_interrupt_requests,
        interrupt_payload,
        parse_interrupt_on,
    )

    interrupt_cfg = parse_interrupt_on((mission.get("execution") or {}).get("interrupt_on"))
    if resume_decision is not None and resume_decision not in ALLOWED_DECISIONS:
        raise ValueError(f"resume_decision must be one of {list(ALLOWED_DECISIONS)}")
    # Tracing for direct callers (worker, eval, langgraph dev): the API
    # lifespan already calls this for its own process. No-op without a key.
    from infra.langsmith_setup import setup_langsmith

    setup_langsmith()
    setup_mlflow_tracing()
    # Option C: resolve the active AgentVersion ONCE, up front, so
    # every execution records it — including hybrid runs that never
    # escalate to the Deep Agent (previously the version was resolved
    # only inside deep_agent_node, so capability-only runs kept
    # agent_version NULL). Best-effort: a DB failure leaves it NULL
    # and the run continues — but the note below records that it ran
    # without the pinned allowed_tools gate, instead of silently
    # falling back to pre-versioning behaviour.
    agent_id = mission.get("agent_id") or ""
    agent_version, agent_version_drift, _version_failed = await _resolve_agent_version_async(
        agent_id
    )
    version_note = (
        _ungated_version_note(agent_id, _version_failed)
        if agent_id and agent_version is None
        else None
    )
    initial_state: MissionState = {
        "execution_id": execution_id,
        "mission_id": mission.get("mission_id", ""),
        "mission": mission,
        "input": input_data,
        "mode": (mission.get("execution") or {}).get("mode", "hybrid"),
        "plan": [],
        "evidence": [],
        "result": None,
        "status": "RUNNING",
        "errors": [],
        "notes": [version_note] if version_note else [],
        "hook_events": [],
        "agent_version": agent_version.version if agent_version is not None else None,
        "agent_version_drift": agent_version_drift,
        "session_id": session_id,
        "session_history": session_history,
        "user_id": user_id,
    }
    # Tracing (docs/sessions.md): the execution/session identity rides
    # in the LangSmith config (metadata + tags, propagated to child
    # runs) and in one tagged MLflow run per execution (autolog traces
    # link to it via mlflow.sourceRun).
    from runtime.tracing import (
        build_run_metadata,
        build_run_tags,
        mlflow_execution_run,
    )

    trace_metadata = build_run_metadata(
        execution_id, mission.get("mission_id", ""), agent_id or None, session_id
    )
    trace_tags = build_run_tags(mission.get("mission_id", ""), agent_id or None, session_id)
    # The checkpointer context must stay open for the whole invoke: the
    # saver borrows the connection from PostgresSaver.from_conn_string.
    with mlflow_execution_run(
        execution_id, mission.get("mission_id", ""), agent_id or None, session_id
    ):
        async with _mission_checkpointer_async(interrupt_cfg is not None) as checkpointer:
            if interrupt_cfg is not None and checkpointer is None:
                raise RuntimeError(
                    "execution.interrupt_on requires a checkpointer: set "
                    "CHECKPOINT_ENABLED=true and install the "
                    "postgres-checkpoint extra (or run in dev)"
                )
            graph = (
                build_mission_graph(checkpointer=checkpointer) if checkpointer else mission_graph
            )
            from app.config import settings as app_settings

            config: dict = {
                "metadata": trace_metadata,
                "tags": trace_tags,
                "recursion_limit": app_settings.graph_recursion_limit,
            }
            resume = False
            prior_turn_on_thread = False
            if checkpointer:
                # Phase 4 (F8): the thread is the RUNTIME's thread
                # (per-session), not the execution's — resolved once
                # here so the snapshot read, the resume and the fresh
                # invoke all use the same thread.
                from runtime.mission_runtime import resolve_run_thread_id

                _run_thread_id = resolve_run_thread_id(
                    mission,
                    {"session_id": session_id, "mission_id": mission.get("mission_id", "")},
                    input_data,
                    explicit_thread_id=mission_runtime_thread_id,
                    execution_id=execution_id,
                )
                config["configurable"] = {"thread_id": _run_thread_id}
                try:
                    # Async read (Phase G): the async saver and the
                    # memory savers all have aget_tuple. The sync
                    # get_tuple fallback stays behind this guard for a
                    # sync-only saver supplied by a test double — it
                    # runs a short sync read on the loop, never in
                    # production (the async saver is used there).
                    aget_tuple = getattr(checkpointer, "aget_tuple", None)
                    if aget_tuple is not None:
                        snapshot = await aget_tuple(config)
                    else:
                        snapshot = checkpointer.get_tuple(config)
                    # Phase 4 (F8): the thread is shared by every
                    # execution of the runtime, so "a checkpoint exists"
                    # no longer means "this run was interrupted". Only
                    # a checkpoint written by THIS execution (redelivery
                    # or an interrupt resume) is resumed; a checkpoint
                    # left by an earlier turn means a new turn, which
                    # must run from START with its own input — resuming
                    # it would replay the previous turn's final state.
                    snap_meta = (getattr(snapshot, "metadata", None) or {}) if snapshot else {}
                    resume = (
                        snapshot is not None
                        and snapshot.checkpoint is not None
                        and snap_meta.get("execution_id") == execution_id
                    )
                    prior_turn_on_thread = (
                        snapshot is not None
                        and snapshot.checkpoint is not None
                        and not resume
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not read checkpoint for %s: %s", execution_id, exc)
            if resume_decision is not None:
                if checkpointer is None:
                    raise RuntimeError(f"Cannot resume execution {execution_id}: no checkpointer")
                if not resume:
                    raise RuntimeError(
                        f"Cannot resume execution {execution_id}: no checkpoint found"
                    )
                from langgraph.types import Command

                final_state = await _graph_ainvoke(
                    graph, Command(resume=resume_decision), config=config
                )
            else:
                if resume:
                    graph_input = None
                elif prior_turn_on_thread:
                    graph_input = fresh_turn_input(initial_state)
                else:
                    graph_input = initial_state
                final_state = await _graph_ainvoke(graph, graph_input, config=config)
            # A pause on interrupt_on surfaces as __interrupt__ in the
            # returned state (updates made before interrupt() are NOT
            # preserved — verified empirically). Translate it into the
            # INTERRUPTED status + the pending calls, so the worker can
            # persist them and the resume endpoint knows what waits.
            if "__interrupt__" in final_state:
                requests = extract_interrupt_requests(final_state["__interrupt__"])
                final_state = {
                    **final_state,
                    "status": INTERRUPTED,
                    "interrupt": interrupt_payload(requests),
                }
    return dict(final_state)


def fresh_turn_input(initial_state: dict) -> dict:
    """Graph input for a NEW turn on a thread that already has a checkpoint.

    Phase 4 (F8) shares one checkpointer thread across every execution
    of a mission runtime, but ``MissionState`` is per execution. A
    fresh ``ainvoke(initial_state)`` on that thread MERGES the input
    into the previous turn's channels: the ``add``-reducer channels
    (``errors``, ``evidence``, ``notes``, ``plan``, ``hook_events``)
    append to every earlier turn's values — so one failed turn made
    every later turn on the thread fail with the old errors — and the
    plain channels this input does not set (``todos``,
    ``mission_runtime_id``, ``interrupt``) keep the previous turn's
    values. This returns the input that starts the turn from the same
    state a brand-new thread would: reducer channels are overwritten
    (``langgraph.types.Overwrite`` bypasses the reducer), every other
    ``MissionState`` channel is set from ``initial_state`` or cleared
    to None (nodes read them with ``state.get(...) or default``).
    """
    import typing

    from langgraph.types import Overwrite

    hints = typing.get_type_hints(MissionState, include_extras=True)
    out: dict = {}
    for key, hint in hints.items():
        has_reducer = typing.get_origin(hint) is typing.Annotated and any(
            callable(m) for m in getattr(hint, "__metadata__", ())
        )
        value = initial_state.get(key)
        out[key] = Overwrite(list(value or [])) if has_reducer else value
    for key, value in initial_state.items():
        out.setdefault(key, value)
    return out


def run_mission(
    mission: dict,
    input_data: dict,
    execution_id: str,
    session_history: dict | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    resume_decision: str | None = None,
    mission_runtime_thread_id: str | None = None,
) -> dict:
    """Sync wrapper over :func:`run_mission_async` (same signature,
    same return) for the non-worker callers — seeds, scripts,
    lark_frame, evals, tests (R8). Must not be called from a running
    event loop (``asyncio.run``). The Celery worker calls
    ``run_mission_async`` directly via ``asyncio.run``."""
    return asyncio.run(
        run_mission_async(
            mission,
            input_data,
            execution_id,
            session_history=session_history,
            session_id=session_id,
            user_id=user_id,
            resume_decision=resume_decision,
            mission_runtime_thread_id=mission_runtime_thread_id,
        )
    )
