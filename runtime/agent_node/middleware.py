"""The run's middleware: hook middleware, built-in exclusion, flow copy."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RunMiddleware:
    """Middleware for the free-form agent and for the flow agents."""

    hook: object
    # The free-form agent's list: hook middleware (+ built-in exclusion).
    main: list
    # The flow agents' list: a hook copy without stop_completion
    # (+ exclusion); same as ``main`` when the run is not a flow.
    flow: list
    flow_hook: object | None = None

    def attach_sandbox(self, backend, export_started_at) -> None:
        """Give the hook middleware (and its flow copy) the run's sandbox."""
        for hook in (self.hook, self.flow_hook):
            if hook is not None:
                hook.sandbox_backend = backend
                hook.export_run_started_at = export_started_at


def open_run_budget(state: dict, input_data: dict, runtime_info: dict | None) -> float:
    """Load what the run already spent; return the multiplier on its budget.

    A todo that hit the budget last cycle while still making progress
    gets more; an interactive run past the daily cost cap gets less.
    """
    from runtime.hooks.middleware import SCHEDULED_ACTIVE_MODES
    from runtime.llm_cost import LEDGER, cost_degraded, degraded_worker_budget_ratio
    from runtime.mission_runtime import adaptive_budget_scale, round_target_todo_id

    scale = 1.0
    try:
        LEDGER.open(state.get("execution_id") or "")
        info = runtime_info or {}
        scale = adaptive_budget_scale(
            info.get("work_state"),
            round_target_todo_id(input_data or {}),
            int(info.get("cycles_completed") or 0),
        )
        mission_id = state.get("mission_id") or ""
        mode = (input_data or {}).get("mode")
        if mode not in SCHEDULED_ACTIVE_MODES and cost_degraded(mission_id):
            scale *= degraded_worker_budget_ratio()
    except Exception as exc:  # noqa: BLE001 — the scale never breaks a run
        logger.warning("Run budget scale failed open: %s", exc)
    if scale != 1.0:
        logger.info("Run budget x%.2f (execution %s)", scale, state.get("execution_id"))
    return scale


def build_run_middleware(
    *,
    state: dict,
    mission: dict,
    input_data: dict,
    context: dict,
    hook_registry,
    harness,
    history_block: str,
    task_context: str,
    run_runtime,
    use_flow: bool,
    budget_scale: float = 1.0,
) -> RunMiddleware:
    """One hook middleware per run, over the registry the node dispatched on.

    It denies dangerous tool calls, injects feedback on tool results,
    forces extra turns when the agent stops with no evidence (capped by
    execution.stop_max_continues), and trims the run's own turns to the
    history budget minus the history block already rendered.
    """
    from runtime.context_budget import (
        default_max_result_tokens,
        effective_history_tokens,
        estimate_text_tokens,
    )
    from runtime.deep_agent import builtin_tools_exclusion
    from runtime.hooks import HookMiddleware

    hook = HookMiddleware(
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
        # Real tokens: the trimmer measures the history block in real
        # tokens, so reserving in estimate units over-allocates.
        reserved_history_tokens=estimate_text_tokens(history_block),
        history_budget_tokens=effective_history_tokens(mission, harness=harness),
        output_files_required=harness.output_files.required,
        sequential_tool_names=frozenset(harness.tool_calls.sequential),
        tool_budget_tools=frozenset(harness.tool_budget.tools),
        # None = derive from the window ratio (TOOL_RESULT_SHARE); an
        # explicit YAML value overrides, 0 disables the budget.
        tool_budget_max_result_tokens=(
            harness.tool_budget.max_result_tokens
            if harness.tool_budget.max_result_tokens is not None
            else default_max_result_tokens()
        ),
        tool_budget_max_calls=dict(harness.tool_budget.max_calls or {}),
        # The run's agent object, for hooks that read per-run agent state.
        agent=context.get("agent"),
        # The run's determined mission runtime; None (undetermined)
        # makes the middleware deny `task`.
        mission_runtime=run_runtime.to_dict() if run_runtime else None,
        harness=harness,
    )
    hook.task_context_block = task_context
    hook.budget_scale = budget_scale
    main = [hook]
    # Missions that deny built-in tools (harness builtin_tools.deny)
    # get the exclusion middleware; others keep the default list (a
    # sandbox mission needs `execute`).
    exclusion = builtin_tools_exclusion(
        state.get("mission_id"),
        mission.get("execution") or {},
        harness=harness,
        agent=context.get("agent"),
    )
    if exclusion is not None:
        main.append(exclusion)
    if not use_flow:
        return RunMiddleware(hook=hook, main=main, flow=main)
    # A flow agent that stops without tools is usually asking the user
    # a question, so its registry drops stop_completion. The shallow
    # copy shares the events list (its hook events still land in the
    # run's hook_events) but keeps its own counters.
    flow_hook = copy.copy(hook)
    flow_hook.registry = hook_registry.with_only(
        [n for n in hook_registry.handler_names() if n != "stop_completion"]
    )
    flow = [flow_hook]
    if exclusion is not None:
        flow.append(exclusion)
    return RunMiddleware(hook=hook, main=main, flow=flow, flow_hook=flow_hook)
