"""Hook middleware — the in-agent half of the hooks system.

``HookMiddleware`` is a ``langchain`` ``AgentMiddleware`` (verified
against the installed ``langchain`` package: ``before_agent`` /
``after_agent`` / ``wrap_tool_call`` / ``after_model`` with
``@hook_config(can_jump_to=["model"])`` for the jump back to the model).
It translates hook decisions into agent behavior:

- ``before_agent`` — SessionStart: handlers may return
  ``additional_context``, injected as a system message (the Hooks v2
  load-context pattern).
- ``before_model`` — context budget: trims the oldest complete
  conversation turns (AIMessage + its ToolMessages) when the turn
  total exceeds the effective history budget (HISTORY_TOKENS minus
  the history/long-term-memory blocks rendered for the run,
  ``reserved_history_tokens``), via ``RemoveMessage`` — system/human
  messages are never removed. It ALSO trims when the WHOLE prompt
  exceeds 80% of the window (TOTAL_TRIM_TOKENS): the turn budget
  then becomes the 80% cap minus the never-removed system/human
  messages, so a fat prompt is pulled back under the cap before it
  eats the output reserve. Before the removal goes out, the
  trimmed turns are encoded into long-term memory
  (``runtime/long_term_memory.py``) so a later execution can
  retrieve them by keyword — encode-then-remove, never the reverse.
  If every trimmable turn is gone and the total is still over (pinned
  buckets overran), the run proceeds with a warning.
  A trimming failure never fails the run.
- ``wrap_tool_call`` — PreToolUse: a ``deny`` returns an error
  ``ToolMessage`` and the tool never runs. PostToolUse /
  PostToolUseFailure: ``feedback`` text is appended to the tool result
  the agent sees. A tool that raises is turned into an error
  ``ToolMessage`` instead of crashing the run (same "error evidence is
  still evidence" rule as the capability graphs).
- ``after_model`` — Stop: fires only when the agent's last message has
  no tool calls (it is about to stop). A ``continue`` decision returns
  ``{"messages": [nudge], "jump_to": "model"}`` — one more model turn,
  capped per run.
- ``after_agent`` — SessionEnd for the agent run (the worker also
  dispatches SessionEnd for the whole execution).

One instance is built per run in ``deep_agent_node`` and keeps the
run's hook record in ``events`` (one dict per dispatch: event, tool,
decision actions, message) so the node can surface interventions in
the execution state. Like the token/audit handler, a middleware
failure never fails the run — and like it, the middleware touches
the DB only through one best-effort writer: the long-term-memory
encoder, whose failure is logged while the trim still goes ahead.
"""

from __future__ import annotations

import logging
import threading

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import (
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

from runtime.context_budget import (
    HISTORY_TOKENS,
    TOTAL_TRIM_TOKENS,
    group_turns,
    message_tokens,
    trim_history,
)
from runtime.hooks.events import HookContext, HookDecision, HookEvent
from runtime.hooks.registry import HookRegistry
from runtime.long_term_memory import encode_texts, turn_text

logger = logging.getLogger(__name__)

# Layer-2 mission gate (phase 2, D5 tier 2 safety net): a `task` call
# (worker/subagent delegation — the same tool name for the GP subagent
# and the worker) is denied when no mission runtime was determined for
# this run. The denial is an error ToolMessage, so the model sees it
# and can correct course (ask the user which mission this belongs to)
# instead of retrying a call that can never run. The tool never runs
# and no budget slot is consumed — the check sits before the sequential
# defer and the call-cap reservation in both twins.
MISSION_RUNTIME_TASK_DENIED = (
    "Tool 'task' (worker/subagent) is blocked: no mission_runtime has "
    "been determined for this run, so I must not delegate work to a "
    "worker or subagent yet. Ask the user which mission this work "
    "belongs to (or confirm the mission) instead of calling 'task' "
    "again — do not retry 'task' until the mission is determined."
)

# Phase 6 (final, W4): `subagent_type` enforcement. The `task` tool
# requires a subagent_type, but nothing checked the value — a model
# inventing a type only failed later inside deepagents. Deny here,
# at the same point as the layer-2 gate, with the available types
# listed so the model can correct course. A missing type is denied
# whenever the declared set is known (even a single-worker mission
# still has the implicit general-purpose subagent, so there is never
# exactly one type to default to — guessing would send file work to
# a sandbox-less GP agent or research to the worker).
SUBAGENT_TYPE_DENIED_TEMPLATE = (
    "Tool 'task' is blocked: subagent_type {given} is not a subagent "
    "declared for this mission. Available subagent types: {available}. "
    "Call 'task' again with one of the available types, or do the work "
    "directly instead of delegating — do not invent a subagent type."
)
SUBAGENT_TYPE_MISSING_TEMPLATE = (
    "Tool 'task' is blocked: subagent_type is required — the call did "
    "not name which subagent should do the work. Available subagent "
    "types: {available}. Call 'task' again with one of the available "
    "types, or do the work directly instead of delegating."
)

# Phase 6 (final, W2): the worker's own budget. When a worker
# middleware instance carries a WorkerBudget, its tool calls draw
# from a SEPARATE pool (its own SharedRunCounters — see for_subagent):
# the worker is blocked at its own cap even while the main agent
# still has budget, and the main agent hitting its cap never touches
# the worker's pool. The denial names the cap so the worker model
# stops delegating further instead of retrying.
WORKER_BUDGET_EXHAUSTED_TEMPLATE = (
    "Worker tool budget exhausted: this worker run already made "
    "{used} tool call(s) (cap {cap} per run). Stop calling tools and "
    "return what you have so far — do not retry the tool call."
)

# Subagent hooks: tool-level events only — derived from BUILTIN_HOOKS so new
# PreToolUse/PostToolUse handlers apply automatically.
SUBAGENT_EXCLUDED_HOOK_EVENTS = frozenset(
    {
        HookEvent.SESSION_START,
        HookEvent.SESSION_END,
        HookEvent.USER_PROMPT_SUBMIT,
        HookEvent.STOP,
        HookEvent.SUBAGENT_START,
        HookEvent.SUBAGENT_STOP,
        HookEvent.NOTIFICATION,
        HookEvent.PERMISSION_REQUEST,
        HookEvent.PRE_COMPACT,
    }
)
SUBAGENT_TOOL_HOOK_EVENTS = frozenset(
    {
        HookEvent.PRE_TOOL_USE,
        HookEvent.POST_TOOL_USE,
        HookEvent.POST_TOOL_USE_FAILURE,
    }
)


def builtin_subagent_hook_names() -> list[str]:
    """Built-in hook names safe for subagents (tool enforcement only)."""
    from runtime.hooks.builtin import BUILTIN_HOOKS

    names: list[str] = []
    for name, pairs in BUILTIN_HOOKS.items():
        events = {event for event, _handler in pairs}
        if events & SUBAGENT_EXCLUDED_HOOK_EVENTS:
            continue
        if events & SUBAGENT_TOOL_HOOK_EVENTS:
            names.append(name)
    return names


class SharedRunCounters:
    """Thread-safe counters shared by main agent + subagent middleware."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tool_calls_made = 0
        self.tool_budget_tokens_used = 0
        # mcp_budget: subtotal of tool_budget_tokens_used consumed by
        # MCP-origin tools. Enforcement (block/truncate) uses the
        # common total vs max_result_tokens; this counter exists only
        # so logs/audit can tell how much of the pool MCP ate.
        self.mcp_budget_tokens_used = 0
        self.tool_budget_calls: dict[str, int] = {}

    def increment_tool_calls(self) -> int:
        with self._lock:
            self.tool_calls_made += 1
            return self.tool_calls_made

    def snapshot_tool_calls(self) -> int:
        with self._lock:
            return self.tool_calls_made

    def reserve_budget_call(self, tool_name: str, cap: int | None) -> bool:
        """Atomically reserve one call slot before the tool runs."""
        if cap is None:
            return True
        with self._lock:
            used = self.tool_budget_calls.get(tool_name, 0)
            if used >= cap:
                return False
            self.tool_budget_calls[tool_name] = used + 1
            return True

    def release_budget_call(self, tool_name: str) -> None:
        """Rollback a reserved call when the tool never completed charging."""
        with self._lock:
            used = self.tool_budget_calls.get(tool_name, 0)
            if used > 0:
                self.tool_budget_calls[tool_name] = used - 1


class HookMiddleware(AgentMiddleware):
    """Per-run hook middleware for one Deep Agent invocation."""

    def __init__(
        self,
        registry: HookRegistry,
        *,
        execution_id: str = "",
        mission_id: str = "",
        tenant: str = "default",
        agent_id: str = "",
        mission: dict | None = None,
        input_data: dict | None = None,
        evidence_count: int = 0,
        max_continues: int = 3,
        session_id: str = "",
        allowed_tools: list | None = None,
        capabilities: list | None = None,
        reserved_history_tokens: int = 0,
        history_budget_tokens: int | None = None,
        shared_counters: SharedRunCounters | None = None,
        events_sink: list | None = None,
        subagent_mode: bool = False,
        sandbox_backend=None,
        export_run_started_at: float | None = None,
        output_files_required: bool = False,
        sequential_tool_names: frozenset[str] | None = None,
        tool_budget_tools: frozenset[str] | None = None,
        tool_budget_max_result_tokens: int = 0,
        tool_budget_max_calls: dict[str, int] | None = None,
        agent=None,
        # The run's already-resolved harness model (the mission graph
        # resolves once per run); carried onto every HookContext so
        # handlers read flags off it instead of re-resolving.
        harness=None,
        # Phase 2 (mission_runtime gate, layer 2): the run's determined
        # runtime — a MissionRuntime, its to_dict() snapshot, or None
        # to read it from ``input_data["mission_runtime"]`` via the
        # single accessor (``runtime.mission_runtime.get_mission_runtime``;
        # under F3 that accessor becomes the DB lookup, the gate does
        # not change). ``None`` after both means undetermined: `task`
        # calls are denied (see _mission_runtime_task_denial).
        mission_runtime=None,
        # Phase 6 (final, W2): the worker's own budget pool. Only the
        # worker middleware instance carries one (set by
        # ``for_subagent(worker_budget=...)`` at the worker's single
        # build site); the main agent and the GP subagent leave it
        # None and keep sharing the caller's counters as before.
        worker_budget=None,
    ):
        self.registry = registry
        self.execution_id = execution_id
        self.mission_id = mission_id
        self.tenant = tenant
        self.agent_id = agent_id
        self.agent = agent
        self.harness = harness
        self.mission = mission or {}
        self.input_data = input_data or {}
        from runtime.mission_runtime import get_mission_runtime

        self.mission_runtime = get_mission_runtime(
            mission_runtime if mission_runtime is not None else self.input_data
        )
        self.evidence_count = evidence_count
        self.max_continues = max_continues
        self.session_id = session_id
        self.allowed_tools = list(allowed_tools or [])
        self.capabilities = list(capabilities or [])
        # History/LTM blocks rendered into the system prompt for this
        # run (see runtime/context_budget.py): the trim budget for the
        # run's own turns is the mission's effective history budget
        # (HISTORY_TOKENS, or HISTORY + RETRIEVAL for missions without
        # pre-retrieval — see effective_history_tokens) minus these,
        # so the history slice is shared instead of overspent. 0 keeps
        # the old behaviour (turns alone may use the whole slice).
        self.reserved_history_tokens = max(0, int(reserved_history_tokens or 0))
        self.history_budget_tokens = (
            int(history_budget_tokens)
            if history_budget_tokens
            else HISTORY_TOKENS
        )
        self.shared_counters = shared_counters or SharedRunCounters()
        # Phase 6 (W2): a worker instance carries its own budget (set
        # by for_subagent); everyone else leaves this None. The cap
        # counts this instance's own tool calls (its own
        # SharedRunCounters — see for_subagent), never the caller's.
        self.worker_budget = worker_budget
        self.events_sink = events_sink
        self.subagent_mode = subagent_mode
        self.tool_calls_made = 0
        self.continues = 0
        self.trimmed_messages = 0
        self.trimmed_tokens = 0
        self.encoded_turns = 0
        self.events: list[dict] = []
        self.sandbox_backend = sandbox_backend
        self.export_run_started_at = export_run_started_at
        self.output_files_required = output_files_required
        self.sequential_tool_names = frozenset(sequential_tool_names or ())
        self.tool_budget_tools = frozenset(tool_budget_tools or ())
        self.tool_budget_max_result_tokens = max(
            0, int(tool_budget_max_result_tokens or 0)
        )
        self.tool_budget_max_calls = dict(tool_budget_max_calls or {})

    @classmethod
    def for_subagent(
        cls,
        parent: HookMiddleware,
        *,
        extra_capabilities: tuple[str, ...] | list[str] = (),
        allowed_tools: list[str] | None = None,
        # Phase 6 (final, W2): the worker's own budget. Pass a
        # WorkerBudget ONLY for the worker subagent (its single build
        # site, ``runtime/mission_graph._build_worker_subagent``) — the
        # instance then gets FRESH SharedRunCounters (a separate pool
        # from the caller's) and its tool results charge that pool.
        # The GP subagent (``runtime/deep_agent._subagents_inherit_
        # main_middleware``) does NOT pass one, so it keeps sharing
        # the caller's pool exactly as before — that is the mechanism
        # that distinguishes a worker call from a main/GP call: the
        # worker middleware is the instance built with a budget.
        worker_budget=None,
    ) -> HookMiddleware:
        """Tool-enforcement middleware for a subagent.

        By default it copies the parent's capabilities and allowed
        tools (the general-purpose subagent). A worker subagent with
        its own tools passes its own ``allowed_tools`` (from its
        AgentVersion) and any ``extra_capabilities`` only it may use
        (e.g. the worker's ``web_research`` for tavily — added here,
        in code, never to the calling mission, so the calling agent
        itself never sees tavily).
        """
        sub_registry = parent.registry.with_only(builtin_subagent_hook_names())
        if worker_budget is not None:
            # Separate pool: the worker's calls/results never touch
            # the caller's counters, in either direction. The worker's
            # own allowed tools are its budget list (so every worker
            # tool result charges the worker pool when a token cap is
            # set); per-tool call caps from the parent are NOT copied
            # — the worker's single total cap (WorkerBudget) is the
            # bound, and a parent per-tool cap would double-count
            # across two pools.
            return cls(
                sub_registry,
                execution_id=parent.execution_id,
                mission_id=parent.mission_id,
                tenant=parent.tenant,
                agent_id=parent.agent_id,
                mission=parent.mission,
                input_data=parent.input_data,
                evidence_count=0,
                max_continues=0,
                session_id=parent.session_id,
                allowed_tools=(
                    list(allowed_tools)
                    if allowed_tools is not None
                    else list(parent.allowed_tools)
                ),
                capabilities=[*parent.capabilities, *extra_capabilities],
                reserved_history_tokens=0,
                history_budget_tokens=HISTORY_TOKENS,
                shared_counters=SharedRunCounters(),
                events_sink=parent.events,
                subagent_mode=True,
                sequential_tool_names=parent.sequential_tool_names,
                tool_budget_tools=frozenset(
                    allowed_tools
                    if allowed_tools is not None
                    else parent.allowed_tools
                ),
                tool_budget_max_result_tokens=int(
                    getattr(worker_budget, "max_result_tokens", 0) or 0
                ),
                tool_budget_max_calls={},
                harness=parent.harness,
                mission_runtime=parent.mission_runtime,
                worker_budget=worker_budget,
            )
        return cls(
            sub_registry,
            execution_id=parent.execution_id,
            mission_id=parent.mission_id,
            tenant=parent.tenant,
            agent_id=parent.agent_id,
            mission=parent.mission,
            input_data=parent.input_data,
            evidence_count=0,
            max_continues=0,
            session_id=parent.session_id,
            allowed_tools=(
                list(allowed_tools)
                if allowed_tools is not None
                else list(parent.allowed_tools)
            ),
            capabilities=[*parent.capabilities, *extra_capabilities],
            reserved_history_tokens=0,
            history_budget_tokens=HISTORY_TOKENS,
            shared_counters=parent.shared_counters,
            events_sink=parent.events,
            subagent_mode=True,
            sequential_tool_names=parent.sequential_tool_names,
            tool_budget_tools=parent.tool_budget_tools,
            tool_budget_max_result_tokens=parent.tool_budget_max_result_tokens,
            tool_budget_max_calls=parent.tool_budget_max_calls,
            harness=parent.harness,
            # The subagent runs under the same determined runtime as
            # its caller — the gate reads the same record (a worker has
            # no `task` tool of its own, so this is belt-and-braces for
            # GP subagents spawned through `task`).
            mission_runtime=parent.mission_runtime,
        )

    # -- helpers ------------------------------------------------------
    def _base_context(self) -> HookContext:
        return HookContext(
            execution_id=self.execution_id,
            mission_id=self.mission_id,
            tenant=self.tenant,
            agent_id=self.agent_id,
            mission=self.mission,
            input=self.input_data,
            session_id=self.session_id,
            allowed_tools=list(self.allowed_tools),
            capabilities=list(self.capabilities),
            agent=self.agent,
            harness=self.harness,
        )

    def _mission_runtime_task_denial(
        self, tool_name: str, tool_call_id: str
    ):  # -> ToolMessage | None
        """Layer-2 mission gate (phase 2): deny `task` when undetermined.

        Only the ``task`` tool is gated — it is the only tool that
        delegates to a worker/subagent, and the only one invariant 1
        covers. Every other tool runs as before, with or without a
        runtime. A denial is recorded as a PreToolUse deny (same shape
        as a hook deny) so it shows up in ``hook_events``.
        """
        if tool_name != "task":
            return None
        from runtime.mission_runtime import mission_runtime_determined

        if mission_runtime_determined(self.mission_runtime):
            return None
        logger.info(
            "Mission gate denied tool call 'task': no mission_runtime "
            "determined (execution=%s mission=%s)",
            self.execution_id,
            self.mission_id,
        )
        self._record(
            HookEvent.PRE_TOOL_USE,
            [HookDecision.deny(MISSION_RUNTIME_TASK_DENIED)],
            tool=tool_name,
        )
        return ToolMessage(
            content=MISSION_RUNTIME_TASK_DENIED,
            tool_call_id=tool_call_id,
            status="error",
        )

    def _task_subagent_type_denial(
        self, tool_name: str, tool_input: dict, tool_call_id: str
    ):  # -> ToolMessage | None
        """Phase 6 (W4): deny `task` with an undeclared/missing type.

        Only the ``task`` tool is checked — it is the only tool that
        takes a subagent_type. The declared set comes from the
        mission (``runtime.mission_runtime.declared_subagent_types``):
        when the mission is unknown (no ``execution`` section) the
        check is skipped and deepagents' own validation is the
        backstop. Covers both the flow branch and the free-form
        branch — both call `task` through this middleware instance.
        A denial is recorded as a PreToolUse deny, like the layer-2
        gate, and consumes nothing.
        """
        if tool_name != "task":
            return None
        from runtime.mission_runtime import declared_subagent_types

        declared = declared_subagent_types(self.mission)
        if declared is None:
            return None
        available = ", ".join(sorted(declared))
        given = str((tool_input or {}).get("subagent_type") or "").strip()
        if not given:
            message = SUBAGENT_TYPE_MISSING_TEMPLATE.format(available=available)
        elif given not in declared:
            message = SUBAGENT_TYPE_DENIED_TEMPLATE.format(
                given=repr(given), available=available
            )
        else:
            return None
        logger.info(
            "Subagent-type gate denied tool call 'task': %s "
            "(execution=%s mission=%s)",
            message.split(":")[0],
            self.execution_id,
            self.mission_id,
        )
        self._record(
            HookEvent.PRE_TOOL_USE,
            [HookDecision.deny(message)],
            tool=tool_name,
        )
        return ToolMessage(
            content=message,
            tool_call_id=tool_call_id,
            status="error",
        )

    def _worker_budget_denial(
        self, tool_name: str, tool_call_id: str
    ):  # -> ToolMessage | None
        """Phase 6 (W2): deny a tool call past the worker's own cap.

        Only a middleware instance carrying a WorkerBudget enforces
        this — i.e. only the worker, never the main agent or the GP
        subagent. The count is this instance's own SharedRunCounters,
        so the main agent's remaining budget is irrelevant and the
        worker's spending never touches the main pool. Checked before
        any defer/budget reservation, so a denied call consumes
        nothing. Non-worker tools are unaffected (this instance only
        ever runs worker tools).
        """
        if self.worker_budget is None:
            return None
        cap = int(getattr(self.worker_budget, "max_tool_calls", 0) or 0)
        used = self.shared_counters.snapshot_tool_calls()
        if used < cap:
            return None
        message = WORKER_BUDGET_EXHAUSTED_TEMPLATE.format(used=used, cap=cap)
        logger.info(
            "Worker budget denied tool call %s: %d/%d calls used "
            "(execution=%s mission=%s)",
            tool_name,
            used,
            cap,
            self.execution_id,
            self.mission_id,
        )
        self._record(
            HookEvent.PRE_TOOL_USE,
            [HookDecision.deny(message)],
            tool=tool_name,
        )
        return ToolMessage(
            content=message,
            tool_call_id=tool_call_id,
            status="error",
        )

    def _record(self, event: HookEvent, decisions, **extra) -> None:
        record = {
            "event": event.value,
            "decisions": [d.action for d in decisions],
            "messages": [d.message for d in decisions if d.message],
            **extra,
        }
        target = self.events_sink if self.events_sink is not None else self.events
        target.append(record)

    # -- SessionStart --------------------------------------------------
    def before_agent(self, state, runtime):  # noqa: ARG002 - runtime unused
        if self.subagent_mode:
            return None
        context = self._base_context()
        decisions = self.registry.dispatch(HookEvent.SESSION_START, context)
        self._record(HookEvent.SESSION_START, decisions)
        extra = "\n\n".join(
            d.additional_context for d in decisions if d.additional_context
        )
        if extra:
            return {"messages": [SystemMessage(content=extra)]}
        return None

    async def abefore_agent(self, state, runtime):  # noqa: ARG002 - runtime unused
        """Async twin of :meth:`before_agent` (Phase F, R9a).

        The SESSION_START dispatch is async now: ``retrieval_context``
        awaits its async twin through ``adispatch`` (the audit hook
        is pure and runs inline inside ``adispatch``). Without this,
        the sync delegation would run the sync retrieval hook on the
        event loop. The record + context-join tail is pure sync
        computation, identical to the sync twin.
        """
        if self.subagent_mode:
            return None
        context = self._base_context()
        decisions = await self.registry.adispatch(HookEvent.SESSION_START, context)
        self._record(HookEvent.SESSION_START, decisions)
        extra = "\n\n".join(
            d.additional_context for d in decisions if d.additional_context
        )
        if extra:
            return {"messages": [SystemMessage(content=extra)]}
        return None

    # -- Context budget: trim history before each model call ----------
    def _plan_trim(self, messages) -> dict | None:
        """Pure trim plan for :meth:`before_model` (shared sync/async).

        Returns ``None`` when nothing is trimmable (the over-window
        warning lives here), else a plan dict with the messages to
        remove plus the token accounting. No I/O — the LTM encode of
        the removed turns happens in the caller, sync or async.
        """
        budget = max(0, self.history_budget_tokens - self.reserved_history_tokens)
        # Total-window trigger (in addition to the history slice
        # above): when the WHOLE prompt exceeds 80% of the window,
        # trim the oldest turns until it fits. Only turns are
        # removable, so the turn budget for the total trigger is
        # the 80% cap minus the never-removed system/human messages.
        total_tokens = sum(message_tokens(m) for m in messages)
        turn_tokens = sum(
            message_tokens(m) for turn in group_turns(messages) for m in turn
        )
        total_turn_budget = max(0, TOTAL_TRIM_TOKENS - (total_tokens - turn_tokens))
        total_trigger = total_turn_budget < budget
        effective_budget = min(budget, total_turn_budget)
        remove = trim_history(messages, effective_budget)
        if not remove:
            if total_tokens > TOTAL_TRIM_TOKENS:
                # No trimmable turns at all (e.g. a giant input) —
                # pinned buckets overran; never fail the run.
                logger.warning(
                    "Context budget: total prompt ~%d tokens over "
                    "the 80%% window cap (%d) with no trimmable "
                    "turns; proceeding",
                    total_tokens,
                    TOTAL_TRIM_TOKENS,
                )
            return None
        removed_tokens = sum(message_tokens(m) for m in remove)
        return {
            "remove": remove,
            "budget": budget,
            "total_tokens": total_tokens,
            "removed_tokens": removed_tokens,
            "remaining_total": total_tokens - removed_tokens,
            "total_trigger": total_trigger,
        }

    def _finish_trim(self, plan: dict, encoded_turns: int):
        """Apply a trim plan: counters, logging, RemoveMessage update."""
        remove = plan["remove"]
        self.encoded_turns += encoded_turns
        self.trimmed_messages += len(remove)
        self.trimmed_tokens += plan["removed_tokens"]
        if plan["total_trigger"]:
            logger.info(
                "Context budget: trimmed %d message(s) (~%d tokens); "
                "total prompt ~%d -> ~%d tokens vs 80%% window cap %d",
                len(remove),
                plan["removed_tokens"],
                plan["total_tokens"],
                plan["remaining_total"],
                TOTAL_TRIM_TOKENS,
            )
        else:
            logger.info(
                "Context budget: trimmed %d message(s) (~%d tokens) "
                "to fit the %d-token history budget "
                "(%d reserved for history/LTM blocks)",
                len(remove),
                plan["removed_tokens"],
                plan["budget"],
                self.reserved_history_tokens,
            )
        if plan["remaining_total"] > TOTAL_TRIM_TOKENS:
            # Every trimmable turn is gone and the total is still
            # over: pinned buckets (system/tools/skills/retrieval/
            # input) overran. Never fail the run — proceed, warned.
            logger.warning(
                "Context budget: total prompt ~%d tokens still over "
                "the 80%% window cap (%d) after trimming all turns; "
                "proceeding",
                plan["remaining_total"],
                TOTAL_TRIM_TOKENS,
            )
        # Messages carry ids once they are in the graph state; a
        # missing id cannot be removed by id, so it is left alone.
        remove_ids = [getattr(m, "id", "") or "" for m in remove]
        return {"messages": [RemoveMessage(id=mid) for mid in remove_ids if mid]}

    def before_model(self, state, runtime):  # noqa: ARG002 - runtime unused
        try:
            messages = (state or {}).get("messages") or []
            plan = self._plan_trim(messages)
            if plan is None:
                return None
            # Encode-then-remove on the main agent only — subagent turns
            # can contain untrusted web/tool text and must not enter LTM.
            encoded = 0
            if not self.subagent_mode:
                encoded = encode_texts(
                    self.session_id,
                    self.execution_id,
                    [turn_text(turn) for turn in group_turns(plan["remove"])],
                    source="trim",
                )
            return self._finish_trim(plan, encoded)
        except Exception as exc:  # noqa: BLE001 — trimming never breaks a run
            logger.debug("Context budget trim failed (non-fatal): %s", exc)
            return None

    async def abefore_model(self, state, runtime):  # noqa: ARG002 - runtime unused
        """Async twin of :meth:`before_model` (Phase D, R9a).

        Same trim plan and counters; the LTM encode of the removed
        turns awaits :func:`runtime.long_term_memory.aencode_texts`
        instead of the sync DB write, so trimming no longer blocks
        the event loop.
        """
        from runtime.long_term_memory import aencode_texts

        try:
            messages = (state or {}).get("messages") or []
            plan = self._plan_trim(messages)
            if plan is None:
                return None
            encoded = 0
            if not self.subagent_mode:
                encoded = await aencode_texts(
                    self.session_id,
                    self.execution_id,
                    [turn_text(turn) for turn in group_turns(plan["remove"])],
                    source="trim",
                )
            return self._finish_trim(plan, encoded)
        except Exception as exc:  # noqa: BLE001 — trimming never breaks a run
            logger.debug("Context budget trim failed (non-fatal): %s", exc)
            return None

    # -- Pre/PostToolUse + PostToolUseFailure --------------------------
    def wrap_tool_call(self, request, handler):
        from runtime.tool_call_enforcement import call_with_tool_limits_sync
        from runtime.tool_call_policy import (
            BUDGET_EXHAUSTED_TEMPLATE,
            apply_tool_result_budget,
            budget_token_block_reason,
            sequential_defer_message,
            tool_budget_enabled,
        )
        from runtime.tools.registry import registry as tool_registry

        tool_call = request.tool_call or {}
        tool_name = str(tool_call.get("name") or "")
        tool_input = dict(tool_call.get("args") or {})
        tool_call_id = str(tool_call.get("id") or "")

        # Layer-2 mission gate (phase 2): before any defer, budget
        # reservation, or hook dispatch — a denied `task` consumes
        # nothing and the tool never runs.
        denied = self._mission_runtime_task_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied

        # Phase 6 (W4): the subagent_type must be declared for this
        # mission; phase 6 (W2): a worker instance enforces its own
        # call cap. Both sit here, before any defer or reservation —
        # a denied call consumes nothing.
        denied = self._task_subagent_type_denial(tool_name, tool_input, tool_call_id)
        if denied is not None:
            return denied
        denied = self._worker_budget_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied

        # mcp_budget: MCP-origin tools are charged into the same token
        # pool as the YAML-listed tools (they are not in
        # tool_budget.tools since the split — the gate keys on origin,
        # not on the list). A max_calls entry names an MCP tool the
        # same way it names a builtin one: reserve_budget_call caps
        # it, and a call past the cap is blocked below.
        is_mcp = tool_registry.is_mcp_tool(tool_name)

        deferred = sequential_defer_message(
            request,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            sequential_tools=self.sequential_tool_names,
        )
        if deferred is not None:
            return deferred

        cap_reserved = False
        if (tool_name in self.tool_budget_tools or is_mcp) and tool_budget_enabled(
            budget_tools=self.tool_budget_tools,
            max_result_tokens=self.tool_budget_max_result_tokens,
            max_calls=self.tool_budget_max_calls,
        ):
            with self.shared_counters._lock:
                reason = budget_token_block_reason(
                    self.shared_counters,
                    max_result_tokens=self.tool_budget_max_result_tokens,
                )
            if reason:
                logger.info("Tool budget blocked %s before run: %s", tool_name, reason)
                return ToolMessage(
                    content=BUDGET_EXHAUSTED_TEMPLATE.format(
                        tool_name=tool_name, reason=reason
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
            cap = self.tool_budget_max_calls.get(tool_name)
            if not self.shared_counters.reserve_budget_call(tool_name, cap):
                logger.info(
                    "Tool budget blocked %s before run: call cap %s reached",
                    tool_name,
                    cap,
                )
                return ToolMessage(
                    content=BUDGET_EXHAUSTED_TEMPLATE.format(
                        tool_name=tool_name,
                        reason=f"call cap {cap} reached for {tool_name}",
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
            cap_reserved = cap is not None

        pre = self._base_context()
        pre.tool_name = tool_name
        pre.tool_input = tool_input
        decisions = self.registry.dispatch(HookEvent.PRE_TOOL_USE, pre)
        self._record(HookEvent.PRE_TOOL_USE, decisions, tool=tool_name)
        for decision in decisions:
            if decision.action == "deny":
                logger.info("Hook denied tool call %s: %s", tool_name, decision.message)
                return ToolMessage(
                    content=f"Hook denied tool call '{tool_name}': {decision.message}",
                    tool_call_id=tool_call_id,
                    status="error",
                )

        try:
            # Timeout + retry from the tool's registry entry
            # (runtime/tool_call_enforcement.py): the per-attempt
            # timeout bounds a hanging tool, and transient failures
            # of READ tools are retried up to entry.retry_count.
            # Write tools are never retried (double-send), and a
            # retry never re-reserves the call-cap slot above.
            result = call_with_tool_limits_sync(
                lambda: handler(request),
                entry=tool_registry.get(tool_name),
                tool_name=tool_name,
            )
        except Exception as exc:  # noqa: BLE001 — tool errors are evidence
            if cap_reserved:
                self.shared_counters.release_budget_call(tool_name)
            self.shared_counters.increment_tool_calls()
            if not self.subagent_mode:
                self.tool_calls_made += 1
            failure = self._base_context()
            failure.tool_name = tool_name
            failure.tool_input = tool_input
            failure.error = str(exc)
            fail_decisions = self.registry.dispatch(
                HookEvent.POST_TOOL_USE_FAILURE, failure
            )
            self._record(
                HookEvent.POST_TOOL_USE_FAILURE, fail_decisions, tool=tool_name
            )
            feedback = "\n\n".join(
                d.message for d in fail_decisions if d.action == "feedback" and d.message
            )
            content = f"Tool '{tool_name}' failed: {exc}"
            if feedback:
                content += f"\n\n{feedback}"
            return ToolMessage(content=content, tool_call_id=tool_call_id, status="error")

        self.shared_counters.increment_tool_calls()
        if not self.subagent_mode:
            self.tool_calls_made += 1
        result_content = result.content if isinstance(result, ToolMessage) else ""
        is_error = isinstance(result, ToolMessage) and result.status == "error"
        post_event = (
            HookEvent.POST_TOOL_USE_FAILURE if is_error else HookEvent.POST_TOOL_USE
        )
        post = self._base_context()
        post.tool_name = tool_name
        post.tool_input = tool_input
        post.tool_response = result_content if isinstance(result_content, str) else ""
        post.error = post.tool_response if is_error else ""
        post_decisions = self.registry.dispatch(post_event, post)
        self._record(post_event, post_decisions, tool=tool_name)
        feedback = "\n\n".join(
            d.message for d in post_decisions if d.action == "feedback" and d.message
        )
        if isinstance(result, ToolMessage):
            result = apply_tool_result_budget(
                result,
                shared_counters=self.shared_counters,
                tool_name=tool_name,
                budget_tools=self.tool_budget_tools,
                max_result_tokens=self.tool_budget_max_result_tokens,
                max_calls=self.tool_budget_max_calls,
                is_mcp=is_mcp,
            )
        if feedback and isinstance(result, ToolMessage) and isinstance(
            result.content, str
        ):
            return ToolMessage(
                content=f"{result.content}\n\n{feedback}",
                tool_call_id=result.tool_call_id,
                status=result.status,
            )
        return result

    async def awrap_tool_call(self, request, handler):
        """Async twin of :meth:`wrap_tool_call` (R6 — REQUIRED under
        ``ainvoke``: the langchain base ``awrap_tool_call`` raises
        ``NotImplementedError`` for sync-only middleware, verified
        empirically 2026-12-06).

        Same logic as the sync twin; only the handler invocation is
        awaited. The ``threading.Lock`` is held only around the sync
        budget check — NEVER across an ``await`` (see the ``with``
        block below, which contains no await).
        """
        from runtime.tool_call_enforcement import call_with_tool_limits_async
        from runtime.tool_call_policy import (
            BUDGET_EXHAUSTED_TEMPLATE,
            apply_tool_result_budget,
            budget_token_block_reason,
            sequential_defer_message,
            tool_budget_enabled,
        )
        from runtime.tools.registry import registry as tool_registry

        tool_call = request.tool_call or {}
        tool_name = str(tool_call.get("name") or "")
        tool_input = dict(tool_call.get("args") or {})
        tool_call_id = str(tool_call.get("id") or "")

        # Layer-2 mission gate (phase 2) — same check as the sync twin,
        # before any defer, budget reservation, or hook dispatch.
        denied = self._mission_runtime_task_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied

        # Phase 6 (W4/W2) — same checks as the sync twin: the
        # subagent_type must be declared, and a worker instance
        # enforces its own call cap. Both consume nothing when denied.
        denied = self._task_subagent_type_denial(tool_name, tool_input, tool_call_id)
        if denied is not None:
            return denied
        denied = self._worker_budget_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied

        is_mcp = tool_registry.is_mcp_tool(tool_name)

        deferred = sequential_defer_message(
            request,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            sequential_tools=self.sequential_tool_names,
        )
        if deferred is not None:
            return deferred

        cap_reserved = False
        if (tool_name in self.tool_budget_tools or is_mcp) and tool_budget_enabled(
            budget_tools=self.tool_budget_tools,
            max_result_tokens=self.tool_budget_max_result_tokens,
            max_calls=self.tool_budget_max_calls,
        ):
            # Lock held only around the sync budget check — no await
            # inside (R7: threading.Lock stays; see module docstring).
            with self.shared_counters._lock:
                reason = budget_token_block_reason(
                    self.shared_counters,
                    max_result_tokens=self.tool_budget_max_result_tokens,
                )
            if reason:
                logger.info("Tool budget blocked %s before run: %s", tool_name, reason)
                return ToolMessage(
                    content=BUDGET_EXHAUSTED_TEMPLATE.format(
                        tool_name=tool_name, reason=reason
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
            cap = self.tool_budget_max_calls.get(tool_name)
            if not self.shared_counters.reserve_budget_call(tool_name, cap):
                logger.info(
                    "Tool budget blocked %s before run: call cap %s reached",
                    tool_name,
                    cap,
                )
                return ToolMessage(
                    content=BUDGET_EXHAUSTED_TEMPLATE.format(
                        tool_name=tool_name,
                        reason=f"call cap {cap} reached for {tool_name}",
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
            cap_reserved = cap is not None

        pre = self._base_context()
        pre.tool_name = tool_name
        pre.tool_input = tool_input
        # Phase D: async dispatch — request_permission /
        # enforce_write_preconditions run their DB checks on the async
        # repos here; the remaining PreToolUse handlers are pure sync
        # and run inline inside adispatch. POST_TOOL_USE(_FAILURE)
        # below stays sync dispatch: those handlers are pure.
        decisions = await self.registry.adispatch(HookEvent.PRE_TOOL_USE, pre)
        self._record(HookEvent.PRE_TOOL_USE, decisions, tool=tool_name)
        for decision in decisions:
            if decision.action == "deny":
                logger.info("Hook denied tool call %s: %s", tool_name, decision.message)
                return ToolMessage(
                    content=f"Hook denied tool call '{tool_name}': {decision.message}",
                    tool_call_id=tool_call_id,
                    status="error",
                )

        try:
            # Timeout + retry from the tool's registry entry — async
            # twin of the sync call below (asyncio.wait_for cancels
            # the attempt past the budget; see
            # runtime/tool_call_enforcement.py for the retry rule
            # and the write-tools-are-never-retried guarantee).
            result = await call_with_tool_limits_async(
                lambda: handler(request),
                entry=tool_registry.get(tool_name),
                tool_name=tool_name,
            )
        except Exception as exc:  # noqa: BLE001 — tool errors are evidence
            if cap_reserved:
                self.shared_counters.release_budget_call(tool_name)
            self.shared_counters.increment_tool_calls()
            if not self.subagent_mode:
                self.tool_calls_made += 1
            failure = self._base_context()
            failure.tool_name = tool_name
            failure.tool_input = tool_input
            failure.error = str(exc)
            fail_decisions = self.registry.dispatch(
                HookEvent.POST_TOOL_USE_FAILURE, failure
            )
            self._record(
                HookEvent.POST_TOOL_USE_FAILURE, fail_decisions, tool=tool_name
            )
            feedback = "\n\n".join(
                d.message for d in fail_decisions if d.action == "feedback" and d.message
            )
            content = f"Tool '{tool_name}' failed: {exc}"
            if feedback:
                content += f"\n\n{feedback}"
            return ToolMessage(content=content, tool_call_id=tool_call_id, status="error")

        self.shared_counters.increment_tool_calls()
        if not self.subagent_mode:
            self.tool_calls_made += 1
        result_content = result.content if isinstance(result, ToolMessage) else ""
        is_error = isinstance(result, ToolMessage) and result.status == "error"
        post_event = (
            HookEvent.POST_TOOL_USE_FAILURE if is_error else HookEvent.POST_TOOL_USE
        )
        post = self._base_context()
        post.tool_name = tool_name
        post.tool_input = tool_input
        post.tool_response = result_content if isinstance(result_content, str) else ""
        post.error = post.tool_response if is_error else ""
        post_decisions = self.registry.dispatch(post_event, post)
        self._record(post_event, post_decisions, tool=tool_name)
        feedback = "\n\n".join(
            d.message for d in post_decisions if d.action == "feedback" and d.message
        )
        if isinstance(result, ToolMessage):
            result = apply_tool_result_budget(
                result,
                shared_counters=self.shared_counters,
                tool_name=tool_name,
                budget_tools=self.tool_budget_tools,
                max_result_tokens=self.tool_budget_max_result_tokens,
                max_calls=self.tool_budget_max_calls,
                is_mcp=is_mcp,
            )
        if feedback and isinstance(result, ToolMessage) and isinstance(
            result.content, str
        ):
            return ToolMessage(
                content=f"{result.content}\n\n{feedback}",
                tool_call_id=result.tool_call_id,
                status=result.status,
            )
        return result

    def _output_files_stop_status(self) -> str:
        """present | missing | skipped | unknown (check failed, fail-open)."""
        if not self.output_files_required:
            return "skipped"
        if self.sandbox_backend is None or self.export_run_started_at is None:
            return "skipped"
        from runtime.sandbox.export import has_exportable_files_since_run

        clock_skew = float(getattr(self.sandbox_backend, "_clock_skew", 0.0))
        try:
            present, err = has_exportable_files_since_run(
                self.sandbox_backend,
                self.export_run_started_at,
                clock_skew,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "stop_completion output-files check failed (fail-open): %s", exc
            )
            return "unknown"
        if present is None:
            logger.warning(
                "stop_completion output-files check failed (fail-open): %s", err
            )
            return "unknown"
        return "present" if present else "missing"

    async def _output_files_stop_status_async(self) -> str:
        """Async twin of :meth:`_output_files_stop_status` (Phase F).

        Same present | missing | skipped | unknown contract. The
        sandbox file check awaits the backend's async twin when it
        has one (``has_exportable_files_since_run_async``), else
        runs the sync check off-loop via ``to_thread`` — the
        OpenSandbox SDK is sync-only (``SandboxSync``), so
        ``to_thread`` is the ceiling (R3a). The fast paths
        (not required / no backend / no run start) return without
        any I/O, exactly as the sync twin.
        """
        if not self.output_files_required:
            return "skipped"
        if self.sandbox_backend is None or self.export_run_started_at is None:
            return "skipped"
        from runtime.sandbox.export import has_exportable_files_since_run_async

        clock_skew = float(getattr(self.sandbox_backend, "_clock_skew", 0.0))
        try:
            present, err = await has_exportable_files_since_run_async(
                self.sandbox_backend,
                self.export_run_started_at,
                clock_skew,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "stop_completion output-files check failed (fail-open): %s", exc
            )
            return "unknown"
        if present is None:
            logger.warning(
                "stop_completion output-files check failed (fail-open): %s", err
            )
            return "unknown"
        return "present" if present else "missing"

    # -- Stop (Ralph loop) ---------------------------------------------
    @hook_config(can_jump_to=["model"])
    def after_model(
        self, state, runtime, _output_files_status: str | None = None
    ):  # noqa: ARG002 - runtime unused
        if self.subagent_mode:
            return None
        messages = (state or {}).get("messages") or []
        last = messages[-1] if messages else None
        # Only the stop case reaches this hook: while the agent still
        # has tool calls, it continues to the tools node on its own.
        if last is None or getattr(last, "tool_calls", None):
            return None
        context = self._base_context()
        context.messages = list(messages)
        context.data["tool_calls_made"] = self.shared_counters.snapshot_tool_calls()
        context.data["evidence_count"] = self.evidence_count
        context.data["continues"] = self.continues
        context.data["max_continues"] = self.max_continues
        context.data["output_files_required"] = bool(self.output_files_required)
        if _output_files_status is None:
            _output_files_status = self._output_files_stop_status()
        context.data["output_files_status"] = _output_files_status
        decisions = self.registry.dispatch(HookEvent.STOP, context)
        self._record(HookEvent.STOP, decisions)
        for decision in decisions:
            if decision.action == "continue" and self.continues < self.max_continues:
                self.continues += 1
                logger.info(
                    "Hook Stop continues turn %d/%d: %s",
                    self.continues,
                    self.max_continues,
                    decision.message,
                )
                return {
                    "messages": [HumanMessage(content=decision.message)],
                    "jump_to": "model",
                }
        return None

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):  # noqa: ARG002 - runtime unused
        """Async twin of :meth:`after_model` (Phase F).

        The ``can_jump_to`` config must be on the async method too:
        langchain reads it off the overridden variant for the async
        graph. The sandbox file check awaits the async twin
        (``_output_files_stop_status_async``) instead of running
        the sync SDK check on the loop; the STOP dispatch itself
        stays sync (``stop_completion`` is pure). The precomputed
        status is passed into the sync twin so the rest of the
        body is shared, not duplicated.
        """
        status = await self._output_files_stop_status_async()
        return self.after_model(state, runtime, _output_files_status=status)

    # -- SessionEnd (agent run) -----------------------------------------
    def after_agent(self, state, runtime):  # noqa: ARG002 - unused
        if self.subagent_mode:
            return None
        context = self._base_context()
        context.reason = "agent_finished"
        decisions = self.registry.dispatch(HookEvent.SESSION_END, context)
        self._record(HookEvent.SESSION_END, decisions)
        return None

    async def aafter_agent(self, state, runtime):  # noqa: ARG002 - unused
        """Async twin of :meth:`after_agent` — delegates to the sync
        twin (pure sync computation: registry dispatch + record)."""
        return self.after_agent(state, runtime)
