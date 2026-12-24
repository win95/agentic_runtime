"""Run the agent: the flow subgraph, or one free-form deep agent."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from runtime.agent_node.tools import tools_prompt_text

logger = logging.getLogger(__name__)

_NO_CHECKPOINTER = (
    "execution.interrupt_on requires a checkpointer: set "
    "CHECKPOINT_ENABLED=true and install the postgres-checkpoint extra "
    "(or run in dev)"
)


class RunAborted(Exception):
    """The run ends early with this state update (an error, usually)."""

    def __init__(self, update: dict):
        super().__init__(update)
        self.update = update


def abort(error: str) -> RunAborted:
    return RunAborted({"errors": [error]})


@dataclass
class RunPlan:
    """Everything one agent execution needs, prepared by the node."""

    state: dict
    mission: dict
    input_data: dict
    agent_obj: object
    tools: list
    handler: object
    harness: object
    middleware: object  # RunMiddleware
    sandbox_backend: object | None
    lazy_worker: object  # LazyWorkerSubagent
    base_prompt_text: str
    version_cfg: object | None
    selected_skills: list
    mapped_skills: list
    skill_sources: list | None
    skill_files: dict | None
    blocks: object  # ContextBlocks
    runtime: object  # RunRuntime
    trace_metadata: dict
    trace_tags: list
    interrupt_cfg: dict | None = None
    response_format: object | None = None
    prefix_overruns: list[str] = field(default_factory=list)


def _check_prefix_budget(plan: RunPlan, prompt: str, tools_text: str, skills_text: str) -> None:
    """Advisory check of the fixed prefix (prompt, tools, skills).

    An overrun is logged and noted on the execution; the run still
    proceeds (this is pinned config, not run data). History, LTM and
    retrieval are charged to their own buckets, not this check.
    """
    from runtime.context_budget import check_prefix_budgets

    plan.prefix_overruns = check_prefix_budgets(prompt, tools_text, skills_text)
    for overrun in plan.prefix_overruns:
        logger.warning("Context budget overrun: %s", overrun)


async def run_flow_async(plan: RunPlan) -> dict:
    """Compile the first mapped skill's map into flow agents + a router and run it.

    The flow compiler is the enforcement: code owns the routing, one
    agent per flow.
    """
    from runtime.builtin_tools import BUILTIN_TOOL_NAMES
    from runtime.subgraph.common import tools_for_node
    from runtime.subgraph.flow import build_flow_subgraph, derive_flows, run_flow_subgraph_async

    skill_map = plan.mapped_skills[0].map
    # A flow agent gets only its flow's declared tools and the skills'
    # name + description (the SKILL.md body is not in its prompt):
    # measure what the largest flow actually receives. Built-ins a
    # flow lists (task) come from middleware, not the tool list.
    flow_tools_texts = [
        tools_prompt_text(
            tools_for_node(plan.tools, [t for t in flow.tools if t not in BUILTIN_TOOL_NAMES])
        )
        for flow in derive_flows(skill_map)
    ]
    tools_text = (
        max(flow_tools_texts, key=len) if flow_tools_texts else tools_prompt_text(plan.tools)
    )
    skills_text = "".join(f"{s.name}{s.description}" for s in plan.selected_skills)
    _check_prefix_budget(plan, plan.base_prompt_text, tools_text, skills_text)
    flow_limits = plan.harness.flow_subgraph
    subgraph = build_flow_subgraph(
        skill_map,
        plan.tools,
        plan.base_prompt_text,
        model_config=plan.version_cfg,
        middleware=plan.middleware.flow,
        backend=plan.sandbox_backend,
        pipeline_agent=plan.agent_obj,
        skills=plan.skill_sources,
        files=plan.skill_files,
        callbacks=[plan.handler],
        trace_metadata=plan.trace_metadata,
        trace_tags=plan.trace_tags,
        max_steps=flow_limits.max_steps,
        max_tool_calls_per_flow=flow_limits.max_tool_calls_per_flow,
        max_route_attempts=flow_limits.max_route_attempts,
        # Built only when a routed flow lists `task`.
        worker_subagent_provider=plan.lazy_worker,
        # Prerequisites recorded in earlier turns of this session still
        # count (load_session_history reports them as prior_actions).
        prior_successful_tools=frozenset(
            (plan.state.get("session_history") or {}).get("prior_actions") or ()
        ),
    )
    return await run_flow_subgraph_async(
        subgraph,
        plan.mission,
        plan.input_data,
        session_history=plan.blocks.history,
        history_block=plan.blocks.history_block,
        skill_maps=[s.map for s in plan.mapped_skills],
        trace_metadata=plan.trace_metadata,
        trace_tags=plan.trace_tags,
        session_id=plan.state.get("session_id"),
        execution_id=plan.state.get("execution_id"),
        callbacks=[plan.handler],
        # A flow that lists `task` shows the open todos to the worker.
        todos=plan.runtime.todos,
    )


def _free_form_prompt(plan: RunPlan) -> tuple[str, str]:
    """(system prompt, the part measured against the prefix budget)."""
    from runtime.mission_runtime import render_todo_block
    from runtime.skills.map_plan import render_plan

    prompt = plan.base_prompt_text
    # Skill maps become a plan in the instructions (runtime context,
    # like the skill files, not part of the pinned prompt).
    plan_block = "\n\n".join(render_plan(s.map) for s in plan.mapped_skills)
    if plan_block:
        prompt = prompt + "\n\n" + plan_block
    prompt_for_budget = prompt
    if plan.blocks.history_block:
        prompt = prompt + "\n\n" + plan.blocks.history_block
    # The runtime's open todos: the same plan the flow branch shows.
    todo_block = render_todo_block(plan.runtime.todos)
    if todo_block:
        prompt = prompt + "\n\n" + todo_block
    return prompt, prompt_for_budget


async def _invoke_agent(plan: RunPlan, agent, kwargs: dict) -> dict:
    """run_deep_agent_async, tolerating doubles that predate newer kwargs.

    Doubles without skill_maps / trace kwargs (older tests, eval mocks)
    are retried without each unknown kwarg; any other TypeError is a
    real bug and is re-raised. Resume kwargs are never stripped:
    dropping a resume decision would re-run the agent instead.
    """
    from runtime.deep_agent import run_deep_agent_async

    while True:
        try:
            return await run_deep_agent_async(agent, plan.mission, plan.input_data, **kwargs)
        except TypeError as exc:
            msg = str(exc)
            if "unexpected keyword argument 'skill_maps'" in msg:
                kwargs.pop("skill_maps", None)
            elif "unexpected keyword argument 'trace_metadata'" in msg:
                kwargs.pop("trace_metadata", None)
                kwargs.pop("trace_tags", None)
            elif "unexpected keyword argument 'trace_tags'" in msg:
                kwargs.pop("trace_tags", None)
            else:
                raise


async def _compile_and_invoke_with_checkpointer(plan: RunPlan, definition, kwargs: dict) -> dict:
    """One build+invoke inside a checkpointer context (interrupt mode).

    The checkpoints live in the saver, so closing the context across a
    pause is safe.
    """
    from runtime.deep_agent import build_deep_agent
    from runtime.interrupt import interrupt_checkpointer_async

    async with interrupt_checkpointer_async() as agent_cp:
        if agent_cp is None:
            raise abort(_NO_CHECKPOINTER)
        definition.checkpointer = agent_cp
        agent = plan.agent_obj.compile(definition, build_fn=build_deep_agent)
        return await _invoke_agent(plan, agent, kwargs)


async def _run_with_interrupts(plan: RunPlan, definition, run_kwargs: dict) -> dict:
    """Human-in-the-loop (docs/interrupt.md).

    A gated tool call pauses the deep agent; the pause becomes a
    mission-graph interrupt, and the resume re-builds the agent and
    continues it with the human's decision, up to
    harness.flow_subgraph.max_interrupts_per_run pauses.
    """
    from langgraph.types import interrupt as graph_interrupt

    from runtime.interrupt import ALLOWED_DECISIONS, agent_thread_id, interrupt_payload

    definition.interrupt_on = plan.interrupt_cfg
    run_kwargs["checkpointer_thread_id"] = agent_thread_id(
        plan.state.get("execution_id") or "", plan.runtime.thread_id
    )
    outcome = await _compile_and_invoke_with_checkpointer(plan, definition, run_kwargs)
    pauses = 0
    max_interrupts = plan.harness.flow_subgraph.max_interrupts_per_run
    while outcome.get("interrupted"):
        pauses += 1
        if pauses > max_interrupts:
            raise abort(
                f"Too many human-in-the-loop pauses ({max_interrupts}); refusing to pause again"
            )
        payload = interrupt_payload(outcome.get("interrupt_requests") or [])
        # interrupt() raises GraphInterrupt (or returns the resume
        # value) via contextvars, with no await: it works in an async
        # node (langgraph has no ainterrupt).
        decision = graph_interrupt(payload)
        if decision not in ALLOWED_DECISIONS:
            raise abort(
                f"Invalid resume decision {decision!r}; expected one of {list(ALLOWED_DECISIONS)}"
            )
        resume_kwargs = dict(run_kwargs)
        resume_kwargs["resume_decision"] = decision
        resume_kwargs["resume_request_count"] = len(payload["requests"])
        outcome = await _compile_and_invoke_with_checkpointer(plan, definition, resume_kwargs)
    return outcome


async def run_free_form_async(plan: RunPlan) -> dict:
    """One deep agent with the skill map as prose in its instructions.

    There is no flow declaration to key laziness on, so the worker is
    built before the agent (through the same holder).
    """
    from runtime.deep_agent import build_deep_agent

    system_prompt, prompt_for_budget = _free_form_prompt(plan)
    worker, *_ = await plan.lazy_worker.resolve()
    definition = plan.agent_obj.definition(
        tools=plan.tools,
        instructions=system_prompt,
        skills=plan.skill_sources,
        model_config=plan.version_cfg,
        middleware=plan.middleware.main,
        backend=plan.sandbox_backend,
        # Forwarded to build_deep_agent as extra_subagents (only when set).
        subagents=[worker] if worker else None,
    )
    _check_prefix_budget(
        plan,
        prompt_for_budget,
        tools_prompt_text(plan.tools),
        "".join(s.raw for s in plan.selected_skills),
    )
    run_kwargs: dict = {"callbacks": [plan.handler], "files": plan.skill_files}
    if plan.mapped_skills:
        run_kwargs["skill_maps"] = [s.map for s in plan.mapped_skills]
    run_kwargs["trace_metadata"] = plan.trace_metadata
    run_kwargs["trace_tags"] = plan.trace_tags
    # New build kwargs are only set when configured, so build doubles
    # with fixed signatures keep working (BaseAgent.compile).
    if plan.response_format is not None:
        definition.response_format = plan.response_format
    if plan.interrupt_cfg is None:
        agent = plan.agent_obj.compile(definition, build_fn=build_deep_agent)
        return await _invoke_agent(plan, agent, run_kwargs)
    return await _run_with_interrupts(plan, definition, run_kwargs)
