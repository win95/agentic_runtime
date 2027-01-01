"""Mission Graph — the top-level LangGraph for one workflow family (Layer 3)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import threading
from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph

from infra.config import settings
from infra.mlflow_setup import setup_mlflow_tracing
from runtime.agent_node import deep_agent_node
from runtime.agent_node.version import resolve_agent_version_async, ungated_version_note
from runtime.agents.registry import (
    canonical_capability_name,
    resolve_capability,
)
from runtime.evidence import substantive_evidence_count
from runtime.execution_diagnostics import execution_diagnostic_errors
from runtime.research import research_node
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
    """Run the mission's Capability Graphs (deterministic subgraphs)."""
    mission = state.get("mission") or {}
    capabilities = mission.get("capabilities") or []
    # Capability names do double duty — they route the capability node
    # AND gate tools in registry.check(). The fault tools
    # get_sensor_data (sensor_data) and query_asset_relationships
    # (asset_relations) need their capability declared on the mission
    # or the agent never receives them, even though the agent lists
    # all six tools in allowed_tools. Aliases map to the same
    # subgraph (deduped by `ran` below), so declaring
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


def _grounding_tokens(text: str) -> set[str]:
    """Distinctive words of a root-cause claim (len >= 4)."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4}


def _is_grounded(cause: str, evidence: list) -> bool:
    """True when a root cause is supported by at least one evidence item:"""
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
    """Tool names this mission's capabilities allow (None = cannot tell,"""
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


def _errors_explain_empty_evidence(errors: list[str]) -> bool:
    """True when existing errors already explain why evidence is empty."""
    from runtime.execution_diagnostics import diagnostic_explains_empty_evidence

    if diagnostic_explains_empty_evidence(errors):
        return True
    diag = execution_diagnostic_errors(errors)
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


async def validate_results(state: MissionState) -> dict:
    """Check evidence, output schema and success criteria."""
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
    # A missing scope key means "no check".
    from runtime.scope import scope_violations_in_evidence

    scope_asset = (state.get("input") or {}).get("asset_id")
    for violation in scope_violations_in_evidence(evidence, scope_asset):
        flags.append(violation)
        errors.append(
            f"Evidence outside execution scope: {violation['type']} ({violation['asset_id']})"
        )
    if flags:
        result["validation_flags"] = flags
    if errors:
        return {"result": result, "status": "FAILED", "errors": errors}
    return {"result": result, "status": "SUCCEEDED"}


def route_after_understand(state: MissionState) -> str:
    mode = state.get("mode", "hybrid")
    if mode == "autonomous":
        return "deep_agent"
    if mode == "research":
        return "research"
    return "capability"  # deterministic and hybrid both start with capability


def route_after_capability(state: MissionState) -> str:
    mode = state.get("mode", "hybrid")
    substantive = substantive_evidence_count(state.get("evidence"))
    if mode == "hybrid" and substantive < MIN_EVIDENCE_FOR_HYBRID:
        return "deep_agent"
    return "validate"


def build_mission_graph(checkpointer=None):
    """Compile the Mission Graph. Pass a checkpointer for persistent state"""
    graph = StateGraph(MissionState)
    graph.add_node("understand", understand_mission)
    graph.add_node("capability", capability_node)
    graph.add_node("deep_agent", deep_agent_node)
    graph.add_node("research", research_node)
    graph.add_node("validate", validate_results)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        route_after_understand,
        {"capability": "capability", "deep_agent": "deep_agent", "research": "research"},
    )
    graph.add_conditional_edges(
        "capability", route_after_capability, {"deep_agent": "deep_agent", "validate": "validate"}
    )
    graph.add_edge("deep_agent", "validate")
    graph.add_edge("research", "validate")
    graph.add_edge("validate", END)
    return graph.compile(checkpointer=checkpointer)


# Module-level compiled graph — the entry point for `langgraph dev`
# (see langgraph.json) and the default graph the worker runs. Building it
# is pure graph construction: no LLM call, no DB access, no checkpoint.
mission_graph = build_mission_graph()


def _to_libpq_dsn(url: str) -> str:
    """Convert a SQLAlchemy postgres URL to a libpq DSN."""
    try:
        from sqlalchemy.engine import make_url

        parsed = make_url(url)
        if parsed.drivername.startswith("postgresql"):
            timeout = settings.db_connect_timeout_seconds
            if timeout > 0 and "connect_timeout" not in parsed.query:
                parsed = parsed.update_query_dict({"connect_timeout": str(timeout)})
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
    """Postgres checkpointer (optional, off by default), as a context manager."""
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
    """Async twin of :func:`get_checkpointer` (Phase G, R5(a))."""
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
    """Checkpointer for one :func:`run_mission_async` call (Phase G, R5(a))."""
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
    """Invoke a mission graph, async when it has ``ainvoke``."""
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
    """Run one execution through the Mission Graph and return final state."""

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
    agent_version, agent_version_drift, _version_failed = await resolve_agent_version_async(
        agent_id
    )
    version_note = (
        ungated_version_note(agent_id, _version_failed)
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
            config: dict = {
                "metadata": trace_metadata,
                "tags": trace_tags,
                # Not a working limit: the run budget (runtime/llm_cost.py)
                # stops a run. Same value deepagents sets on its graph.
                "recursion_limit": 9_999,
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
                        snapshot is not None and snapshot.checkpoint is not None and not resume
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
    """Graph input for a NEW turn on a thread that already has a checkpoint."""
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
    """Sync wrapper over :func:`run_mission_async` (same signature,"""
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
