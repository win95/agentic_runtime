"""The Deep Agent node (Layer 4): one agent execution, step by step.

``deep_agent_node`` gates the input, prepares a :class:`RunPlan` (pinned
version, tools, skills, mission runtime, past context, middleware,
sandbox, worker, prompt) and runs it as a flow subgraph or one free-form
deep agent, then turns the outcome into the state update.
"""

from __future__ import annotations

import asyncio
import logging

from langgraph.errors import GraphInterrupt

from infra.config import settings
from runtime.agent_node.context_blocks import build_context_blocks_async
from runtime.agent_node.execute import (
    RunAborted,
    RunPlan,
    abort,
    run_flow_async,
    run_free_form_async,
)
from runtime.agent_node.middleware import build_run_middleware, open_run_budget
from runtime.agent_node.mission_runtime_io import load_run_runtime_async
from runtime.agent_node.result import build_state_update_async
from runtime.agent_node.sandbox import begin_run_export_async, resolve_sandbox_backend_async
from runtime.agent_node.todo_approval import apply_todo_approval
from runtime.agent_node.tools import load_run_tools_async
from runtime.agent_node.version import resolve_run_version_async, version_model_config
from runtime.agent_node.worker import LazyWorkerSubagent
from runtime.agents.registry import resolve_agent
from runtime.observability_resilience import is_observability_transport_error
from runtime.state import MissionState

logger = logging.getLogger(__name__)


def _run_context(state: MissionState, mission: dict, input_data: dict) -> dict:
    """The execution context the registry scopes tools with.

    "input" + "execution_config" feed execution scoping: tools taking
    asset_id refuse any asset other than this execution's, unless the
    mission opts out with execution_config.allow_cross_asset.
    """
    return {
        "mission_id": state.get("mission_id"),
        "execution_id": state.get("execution_id") or "",
        "tenant": "default",
        "capabilities": mission.get("capabilities") or [],
        "input": input_data,
        "execution_config": mission.get("execution") or {},
        "session_id": state.get("session_id") or "",
        "user_id": state.get("user_id"),
    }


async def _hook_registry_after_prompt_gate(state: MissionState, mission: dict, input_data: dict):
    """The run's hook registry, after UserPromptSubmit let the input through.

    The registry holds the built-ins, narrowed to the mission's declared
    hooks when it names any. A blocked input never reaches the agent,
    the tools or the version lookup — the net for executions that skip
    the API's input validation (schedules, admin dispatch).
    """
    from runtime.hooks import HookContext, HookEvent, default_registry, select_hooks

    hook_registry = default_registry().with_only(select_hooks(mission))
    hook_base = HookContext(
        execution_id=state.get("execution_id") or "",
        mission_id=state.get("mission_id") or "",
        tenant="default",
        agent_id=mission.get("agent_id") or "",
        mission=mission,
        input=input_data,
    )
    decisions = await hook_registry.adispatch(HookEvent.USER_PROMPT_SUBMIT, hook_base)
    blocked = [d for d in decisions if d.action == "block"]
    if blocked:
        raise abort(f"Input blocked by hook: {blocked[0].message}")
    return hook_registry


def _run_options(execution_cfg: dict, mission: dict, use_flow: bool):
    """(interrupt_on config, response_format), refusing what flows lack.

    Flow mode cannot pause/resume or return structured output yet:
    fail fast instead of silently running the gated tool.
    """
    from runtime.agent_context import resolve_response_format
    from runtime.interrupt import parse_interrupt_on

    try:
        interrupt_cfg = parse_interrupt_on(execution_cfg.get("interrupt_on"))
    except ValueError as exc:
        raise abort(f"Invalid execution.interrupt_on: {exc}") from exc
    if interrupt_cfg is not None and use_flow:
        raise abort(
            "execution.interrupt_on is not supported with "
            "flow_subgraph.enabled yet (flow resume plumbing is "
            "a follow-up); remove interrupt_on or disable the flow"
        )
    try:
        response_format = resolve_response_format(
            execution_cfg.get("response_format"), mission.get("output_schema")
        )
    except ValueError as exc:
        raise abort(f"Invalid execution.response_format: {exc}") from exc
    if response_format is not None and use_flow:
        raise abort(
            "execution.response_format is not supported with "
            "flow_subgraph.enabled yet; remove response_format or "
            "disable the flow"
        )
    return interrupt_cfg, response_format


def _base_prompt(state: MissionState, mission: dict, agent_version) -> str:
    """The pinned version's prompt, else the agent class's fallback prompt.

    The authenticated user's identity line (never client-supplied; it
    comes from the execution row) is appended so the agent never treats
    another user's data as this user's. Every path builds from it.
    """
    if agent_version is not None:
        prompt = agent_version.prompt_text
    else:
        from runtime.harness.registry import resolve_no_version_system_prompt

        prompt = resolve_no_version_system_prompt(mission.get("agent_id"))
    if state.get("user_id"):
        from runtime.user_identity import identity_line

        prompt = prompt + "\n\n" + identity_line(state["user_id"])
    return prompt


async def _attach_sandbox(state, mission, agent_id, run_middleware):
    """(backend, note, export start) when the mission opts into a sandbox.

    The agent's file tools and `execute` then run in the session's
    OpenSandbox sandbox instead of the in-memory backend; any failure
    falls back to the in-memory backend with a note.
    """
    backend = None
    note = None
    execution_cfg = mission.get("execution") or {}
    if execution_cfg.get("sandbox") is True and state.get("session_id"):
        backend = await resolve_sandbox_backend_async(
            session_id=state["session_id"],
            agent_id=agent_id,
            mission_id=state.get("mission_id") or "",
            execution_config=execution_cfg,
            label="Sandbox backend",
        )
        note = (
            "Sandbox unavailable — in-memory file backend"
            if backend is None
            else f"Sandbox backend: {backend.id}"
        )
    export_started_at = await begin_run_export_async(backend) if backend is not None else None
    run_middleware.attach_sandbox(backend, export_started_at)
    return backend, note, export_started_at


async def _run(state: MissionState, mission: dict, input_data: dict, context: dict) -> dict:
    from runtime.harness.registry import effective_harness_async
    from runtime.middleware import TokenAuditCallbackHandler
    from runtime.mission_runtime import resolve_run_mission_runtime
    from runtime.skills import SKILLS_SOURCE, select_skills, skill_files_for_run
    from runtime.subgraph.flow import use_flow_subgraph
    from runtime.tools.registry import registry
    from runtime.tracing import build_run_metadata, build_run_tags

    hook_registry = await _hook_registry_after_prompt_gate(state, mission, input_data)

    # A todo approval tapped on a Lark card needs no agent run: apply
    # the decision before any tool runs.
    approval = input_data.get("todo_approval") if isinstance(input_data, dict) else None
    if isinstance(approval, dict) and approval.get("approval_ids"):
        return await apply_todo_approval(state, mission, input_data, approval)

    agent_id = mission.get("agent_id") or ""
    version = await resolve_run_version_async(state, agent_id)
    agent_version = version.agent_version
    # A pinned version gates the registry with its allowed tools and
    # runs its prompt/model; the tools still come from the live registry.
    if agent_version is not None:
        context["allowed_tools"] = list(agent_version.allowed_tools or [])

    # The agent object rides in the context so the registry applies its
    # scope policy; it carries this run's input for scope_tool checks.
    # resolve_agent returns a fresh instance per run.
    agent_obj = resolve_agent(agent_id, mission, agent_version)
    context["agent"] = agent_obj
    agent_obj.execution_input = context.get("input") or {}

    tools = await load_run_tools_async(state, mission, context)
    # Logs token usage + tool calls to the DB (best-effort).
    handler = TokenAuditCallbackHandler(
        execution_id=state.get("execution_id") or "",
        mission_id=state.get("mission_id") or "",
        tenant=context.get("tenant") or "default",
        model=agent_version.model if agent_version is not None else settings.llm_model,
    )
    # Skills: the mission's declared skills, else keyword matching. Only
    # the selected files are handed to the agent; none means no skills
    # argument at all. Skills with a ``map:`` drive the plan or the flow.
    selected_skills = select_skills(mission, input_data) or []
    mapped_skills = [s for s in selected_skills if getattr(s, "map", None) is not None]

    execution_cfg = mission.get("execution") or {}
    # The harness is parsed once per run and passed down; it rides on
    # the context beside the agent object.
    harness = await effective_harness_async(state.get("mission_id"), execution_cfg)
    context["harness"] = harness
    use_flow = use_flow_subgraph(
        state.get("mission_id"), mapped_skills, execution_cfg, harness=harness
    )
    runtime = await load_run_runtime_async(state, mission, input_data)
    interrupt_cfg, response_format = _run_options(execution_cfg, mission, use_flow)
    blocks = await build_context_blocks_async(state, input_data, agent_id, agent_version, runtime)
    run_middleware = build_run_middleware(
        state=state,
        mission=mission,
        input_data=input_data,
        context=context,
        hook_registry=hook_registry,
        harness=harness,
        history_block=blocks.history_block,
        task_context=blocks.task_context,
        # Determined by the router, or by rules for runs that bypassed it.
        run_runtime=resolve_run_mission_runtime(mission, state, input_data),
        use_flow=use_flow,
        # In a thread: it reads the Redis cost counters.
        budget_scale=await asyncio.to_thread(open_run_budget, state, input_data, runtime.info),
    )
    sandbox_backend, sandbox_note, export_started_at = await _attach_sandbox(
        state, mission, agent_id, run_middleware
    )
    plan = RunPlan(
        state=state,
        mission=mission,
        input_data=input_data,
        agent_obj=agent_obj,
        tools=tools,
        handler=handler,
        harness=harness,
        middleware=run_middleware,
        sandbox_backend=sandbox_backend,
        lazy_worker=LazyWorkerSubagent(
            mission, state, context, run_middleware.hook, registry
        ),
        base_prompt_text=_base_prompt(state, mission, agent_version),
        version_cfg=version_model_config(agent_version) if agent_version is not None else None,
        selected_skills=selected_skills,
        mapped_skills=mapped_skills,
        skill_sources=[SKILLS_SOURCE] if selected_skills else None,
        skill_files=skill_files_for_run(selected_skills) if selected_skills else None,
        blocks=blocks,
        runtime=runtime,
        trace_metadata=build_run_metadata(
            state.get("execution_id") or "",
            state.get("mission_id") or "",
            mission.get("agent_id") or None,
            state.get("session_id"),
        ),
        trace_tags=build_run_tags(
            state.get("mission_id") or "",
            mission.get("agent_id") or None,
            state.get("session_id"),
        ),
        interrupt_cfg=interrupt_cfg,
        response_format=response_format,
    )
    outcome = await (run_flow_async(plan) if use_flow else run_free_form_async(plan))
    return await build_state_update_async(
        plan,
        outcome,
        agent_version=agent_version,
        agent_version_drift=version.drift,
        version_note=version.note,
        sandbox_note=sandbox_note,
        export_started_at=export_started_at,
    )


async def deep_agent_node(state: MissionState) -> dict:
    """Run the autonomous Deep Agent (Layer 4) with permission-filtered tools."""
    mission = state.get("mission") or {}
    input_data = state.get("input") or {}
    context = _run_context(state, mission, input_data)
    # Every run's context has one declared shape (AgentContext,
    # docs/agent-definition.md): a malformed context fails fast here.
    from runtime.agent_context import validate_agent_context

    problems = validate_agent_context(context)
    if problems:
        return {"errors": problems}
    try:
        return await _run(state, mission, input_data, context)
    except RunAborted as stop:
        return stop.update
    except GraphInterrupt:
        # Human-in-the-loop pause: LangGraph must see it to checkpoint
        # the pause and return __interrupt__ to run_mission.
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
