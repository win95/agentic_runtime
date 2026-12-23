"""Hook middleware — the in-agent half of the hooks system."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import (
    AIMessage,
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

# Worker token budget (tran 2026-12-10): the worker's real bound is the
# cumulative input+output tokens of its MODEL calls in one run (real
# usage metadata; a text estimate only when a response has none). Near
# the cap the worker's next model call carries a notice to finish; at
# the cap its tool calls are denied, it gets one last model call to
# return, and a model that still asks for tools is stopped with the
# partial result + the stop reason.
WORKER_TOKENS_NEARLY_EXHAUSTED_TEMPLATE = (
    "Worker budget nearly exhausted: {used} of {cap} model tokens used "
    "in this run ({pct}%, about {calls_left} model call(s) left at the "
    "current context size). Stop researching now: write the file into "
    "output/, upload it with minio_upload_file and return the "
    "structured result with what you already have."
)
WORKER_TOKENS_EXHAUSTED_TEMPLATE = (
    "Worker token budget exhausted: this worker run already used "
    "{used} model tokens (cap {cap} per run). Stop calling tools and "
    "return the structured result with what you have so far — do not "
    "retry the tool call."
)
WORKER_TOKEN_STOP_REASON_TEMPLATE = (
    "worker token budget exhausted ({used}/{cap} model tokens)"
)

# Call-cap twin of the token stop reason: the worker stopped because its
# tool-call budget ran out (recorded the same way, for the same breaker).
WORKER_CALL_STOP_REASON_TEMPLATE = (
    "worker tool budget exhausted ({used}/{cap} tool calls)"
)

# Execution cost cap (group 1, 2026-12-10): the run stops when its
# metered USD spend reaches the per-execution cap — same stop shape
# as the worker token budget, whichever hits first.
COST_CAP_STOP_REASON_TEMPLATE = (
    "execution cost budget exhausted (${spent:.2f}/${cap:.2f})"
)
COST_CAP_FINAL_NOTICE_TEMPLATE = (
    "Execution cost budget exhausted (${spent:.2f} spent, cap ${cap:.2f}). "
    "Do not call any more tools. Write your final answer now from the "
    "evidence and results already gathered, and note briefly that the "
    "run stopped early on cost."
)

# Group 7 measurement: search-tool calls per execution (the RAG /
# web-research read-backs the adaptive rule may later weigh).
SEARCH_TOOL_NAMES = frozenset(
    {"search_worker_documents", "tavily_search", "tavily_extract"}
)

# Anti-spam DM cap (2026-12-10): only scheduled/active runs are
# capped, and only DMs addressed to a user (open_id/user_id) count.
SCHEDULED_ACTIVE_MODES = frozenset({"remind_tasks", "sync_membership", "active_round"})
DM_CAP_SEND_TOOLS = frozenset({"lark_send_message", "lark_send_card"})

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


def _plain_text(content) -> str:
    """Text of a message content (str or content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content or "")


def _identical_call_key(tool_name: str, tool_input: dict) -> str:
    """Canonical key for one tool call (arg order does not evade it)."""
    try:
        args_json = json.dumps(tool_input, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        args_json = repr(sorted(tool_input.items()))
    return f"{tool_name}:{args_json}"


def _cache_tokens(usage: dict) -> tuple[int, int]:
    """(cache read, cache write) tokens of one usage_metadata dict."""
    details = usage.get("input_token_details")
    details = details if isinstance(details, dict) else {}

    def _num(*values) -> int:
        for value in values:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return max(0, int(value))
        return 0

    read = _num(
        details.get("cache_read"),
        usage.get("cache_read_input_tokens"),
        usage.get("cache_read"),
    )
    write = _num(
        details.get("cache_creation"),
        usage.get("cache_creation_input_tokens"),
        usage.get("cache_creation"),
    )
    return read, write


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
        # No-repeat rule: identical (tool, args) calls this run.
        self.repeat_calls: dict[str, int] = {}

    def count_identical_call(self, key: str) -> int:
        """Count one identical tool call, return its running total."""
        with self._lock:
            total = self.repeat_calls.get(key, 0) + 1
            self.repeat_calls[key] = total
            return total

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
        # Total call cap on the shared pool: the worker's own, inherited
        # by a GP it spawns via `task` (0 = none).
        pool_call_cap: int = 0,
    ):
        self.registry = registry
        self.pool_call_cap = (
            int(getattr(worker_budget, "max_tool_calls", 0) or 0)
            if worker_budget is not None
            else max(0, int(pool_call_cap or 0))
        )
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
        # Worker token meter (tran 2026-12-10): cumulative input+output
        # tokens of this worker instance's model calls in the run.
        self.worker_tokens_used = 0
        # Raw input+output, and the cached part, for the report only
        # (the cap counts worker_tokens_used = raw minus cache reads).
        self.worker_raw_tokens = 0
        self.worker_cached_tokens = 0
        self.worker_cache_creation_tokens = 0
        self.worker_model_calls = 0
        self.worker_estimated_calls = 0
        self.worker_stop_reason: str | None = None
        # Execution cost meter (group 1): USD cents metered by THIS
        # instance's model calls (the run-wide total lives in the
        # process-local ledger in runtime/llm_cost.py).
        self.cost_usd_cents = 0
        self._cost_final_call_granted = False
        self._last_model_text = ""
        # Group 7 measurement: search-tool calls this instance made.
        self.search_tool_calls = 0
        self.worker_uploaded_files: list[dict] = []
        self.worker_auto_upload_errors: list[str] = []
        # Filled by the worker build site (lazy, after the flow's
        # shallow copy of this middleware is made — so it is a shared
        # dict, not an attribute): "auto_uploader" = object with
        # upload_new() (runtime/worker_upload.py), run once each time a
        # `task` call to the worker returns.
        self.worker_shared: dict = {}
        self._worker_final_call_granted = False
        self._worker_last_text = ""
        self._worker_last_call_tokens = 0
        # Re-dispatch context (tran 2026-12-10, D): a block the run
        # builds from session history (prior worker result + files +
        # current date — runtime/worker_context.py). Appended to every
        # `task` description this (caller) instance sends, so the
        # worker starts from what an earlier run already produced.
        self.task_context_block: str | None = None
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
        """Tool-enforcement middleware for a subagent."""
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
            # its caller — the gate reads the same record.
            mission_runtime=parent.mission_runtime,
            # A GP spawned by the worker shares its pool (above) and cap.
            pool_call_cap=parent.pool_call_cap,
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
        """Layer-2 mission gate (phase 2): deny `task` when undetermined."""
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
        """Phase 6 (W4): deny `task` with an undeclared/missing type."""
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
        """Phase 6 (W2): deny a tool call past the worker's own cap."""
        if self.worker_budget is None and not self.pool_call_cap:
            return None
        token_cap = self._worker_token_cap()
        # Tools requested by a call that STARTED under the cap still run
        # (the file write / upload the near-cap notice asked for); only
        # the final call granted past the cap gets its tools denied.
        if token_cap and self._worker_final_call_granted:
            message = WORKER_TOKENS_EXHAUSTED_TEMPLATE.format(
                used=self.worker_tokens_used, cap=token_cap
            )
            self.worker_stop_reason = WORKER_TOKEN_STOP_REASON_TEMPLATE.format(
                used=self.worker_tokens_used, cap=token_cap
            )
            logger.info(
                "Worker token budget denied tool call %s: %d/%d tokens "
                "(execution=%s mission=%s)",
                tool_name,
                self.worker_tokens_used,
                token_cap,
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
        cap = self.pool_call_cap
        used = self.shared_counters.snapshot_tool_calls()
        if used < cap:
            return None
        message = WORKER_BUDGET_EXHAUSTED_TEMPLATE.format(used=used, cap=cap)
        # Call-cap stop, same signal as the token-cap stop (service call).
        self.worker_stop_reason = WORKER_CALL_STOP_REASON_TEMPLATE.format(used=used, cap=cap)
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

    # -- Worker token meter (tran 2026-12-10) ----------------------------
    def _worker_token_cap(self) -> int:
        if self.worker_budget is None:
            return 0
        try:
            return max(0, int(getattr(self.worker_budget, "max_tokens", 0) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _response_messages(response) -> list:
        result = getattr(response, "result", None)
        if result is None:
            return [response] if response is not None else []
        return list(result or [])

    def _count_worker_tokens(self, request, response) -> int:
        """Charge one model call: real usage, else a text estimate."""
        from runtime.context_budget import estimate_text_tokens

        # What the cap counts (tran 2026-12-10): input tokens NOT served
        # from the prompt cache + output tokens. Each call re-sends the
        # whole context, so counting cache hits at full price burned the
        # cap on repeats (live run: >90% of input was cached). LangChain
        # usage_metadata.input_tokens already includes cache reads and
        # cache writes; the cached part is in
        # input_token_details.cache_read (or the provider's own
        # cache_read_input_tokens). Cache WRITES are counted: those
        # tokens are processed for the first time. A provider that
        # reports no cache field has cached == 0, so everything counts.
        real = 0
        raw = 0
        cached = 0
        created = 0
        found = False
        for msg in self._response_messages(response):
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict) and (
                "input_tokens" in usage or "output_tokens" in usage
            ):
                found = True
                in_tok = int(usage.get("input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                read, write = _cache_tokens(usage)
                read = min(read, in_tok)
                raw += in_tok + out_tok
                cached += read
                created += write
                real += (in_tok - read) + out_tok
        if found:
            charged = real
            self.worker_raw_tokens += raw
            self.worker_cached_tokens += cached
            self.worker_cache_creation_tokens += created
        else:
            # Fallback ONLY when the provider returned no usage: estimate
            # prompt (system + messages) + reply from their text.
            self.worker_estimated_calls += 1
            parts = []
            system = getattr(request, "system_message", None)
            if system is not None:
                parts.append(_plain_text(getattr(system, "content", "")))
            for msg in getattr(request, "messages", None) or []:
                parts.append(_plain_text(getattr(msg, "content", "")))
            for msg in self._response_messages(response):
                parts.append(_plain_text(getattr(msg, "content", "")))
                for call in getattr(msg, "tool_calls", None) or []:
                    parts.append(str(call.get("args") or ""))
            charged = sum(estimate_text_tokens(p) for p in parts if p)
            self.worker_raw_tokens += charged
        self.worker_tokens_used += charged
        self.worker_model_calls += 1
        self._worker_last_call_tokens = charged
        for msg in self._response_messages(response):
            text = _plain_text(getattr(msg, "content", ""))
            if text.strip():
                self._worker_last_text = text.strip()
        return charged

    def _worker_budget_request(self, request):
        """Add the near/at-cap notice to this model call (not persisted)."""
        cap = self._worker_token_cap()
        if not cap:
            return request
        from runtime.mission_runtime import WORKER_FINISH_CALLS, WORKER_TOKEN_WARN_RATIO

        used = self.worker_tokens_used
        last = self._worker_last_call_tokens
        calls_left = (cap - used) // last if last else None
        if used >= cap:
            notice = WORKER_TOKENS_EXHAUSTED_TEMPLATE.format(used=used, cap=cap)
        elif used >= cap * WORKER_TOKEN_WARN_RATIO or (
            calls_left is not None and calls_left <= WORKER_FINISH_CALLS
        ):
            notice = WORKER_TOKENS_NEARLY_EXHAUSTED_TEMPLATE.format(
                used=used,
                cap=cap,
                pct=int(used * 100 / cap),
                calls_left=calls_left if calls_left is not None else "?",
            )
        else:
            return request
        messages = [*list(getattr(request, "messages", None) or []), HumanMessage(content=notice)]
        try:
            return request.override(messages=messages)
        except Exception:  # noqa: BLE001 — a request double without override
            return request

    def _worker_stop_response(self):
        """Partial result + stop reason once the token cap is spent."""
        import json as _json

        cap = self._worker_token_cap()
        self.worker_stop_reason = WORKER_TOKEN_STOP_REASON_TEMPLATE.format(
            used=self.worker_tokens_used, cap=cap
        )
        summary = f"Stopped: {self.worker_stop_reason}. Partial result."
        if self._worker_last_text:
            summary += " Last worker notes: " + self._worker_last_text[:2000]
        payload = {
            "files": list(self.worker_uploaded_files),
            "summary": summary,
            "stop_reason": self.worker_stop_reason,
        }
        from langchain.agents.middleware.types import ModelResponse

        return ModelResponse(
            result=[AIMessage(content=_json.dumps(payload, ensure_ascii=False))]
        )

    def _worker_should_hard_stop(self) -> bool:
        cap = self._worker_token_cap()
        if not cap or self.worker_tokens_used < cap:
            return False
        if not self._worker_final_call_granted:
            # One last model call to return the structured result.
            self._worker_final_call_granted = True
            return False
        return True

    def _worker_after_call(self, request, response):
        self._count_worker_tokens(request, response)
        if getattr(response, "structured_response", None) is not None:
            # The structured result is the return itself — keep it.
            return response
        cap = self._worker_token_cap()
        if cap and self._worker_final_call_granted and any(
            getattr(m, "tool_calls", None) for m in self._response_messages(response)
        ) and self.worker_tokens_used >= cap:
            # The last call still asked for tools: stop here.
            return self._worker_stop_response()
        return response

    def _note_worker_tool_result(self, tool_name: str, result) -> None:
        """Remember successful uploads for a partial result on stop."""
        if self.worker_budget is None or tool_name != "minio_upload_file":
            return
        import json as _json

        content = getattr(result, "content", result)
        data = content
        if isinstance(content, str):
            try:
                data = _json.loads(content)
            except (TypeError, ValueError):
                return
        if isinstance(data, dict) and data.get("object_key") and not data.get("error"):
            self.worker_uploaded_files.append(
                {
                    "minio_key": data.get("object_key"),
                    "filename": data.get("filename"),
                    "size": data.get("size"),
                    "url": data.get("url"),
                }
            )

    # -- Execution cost cap (group 1) ----------------------------------
    def _cost_cap_cents(self) -> int:
        """Per-execution USD cap in cents (0 = off)."""
        try:
            from runtime.llm_cost import execution_cost_cap_cents

            return execution_cost_cap_cents()
        except Exception:  # noqa: BLE001 — cost unreadable: cap off
            return 0

    def _cost_cap_tripped(self) -> bool:
        """Whether this execution already spent its cost cap."""
        if not self.execution_id:
            return False
        cap = self._cost_cap_cents()
        if not cap:
            return False
        try:
            from runtime.llm_cost import LEDGER

            return LEDGER.total_cents(self.execution_id) >= cap
        except Exception:  # noqa: BLE001 — ledger unreadable: not tripped
            return False

    def _meter_model_cost(self, response) -> None:
        """Charge this model call's USD cost into the run ledger."""
        try:
            from runtime.llm_cost import LEDGER
        except Exception:  # noqa: BLE001 — ledger unavailable: skip
            return
        for msg in self._response_messages(response):
            usage = getattr(msg, "usage_metadata", None)
            if not isinstance(usage, dict):
                continue
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            if not in_tok and not out_tok:
                continue
            meta = getattr(msg, "response_metadata", None) or {}
            model = str(meta.get("model") or "")
            charged = LEDGER.add(self.execution_id, model, in_tok, out_tok)
            self.cost_usd_cents += charged
            text = _plain_text(getattr(msg, "content", ""))
            if text.strip():
                self._last_model_text = text.strip()

    def _cost_spent_and_cap(self) -> tuple[float, float]:
        """(spent USD, cap USD) for this execution, for messages."""
        try:
            from runtime.llm_cost import LEDGER, execution_cost_cap_cents

            return (
                LEDGER.total_cents(self.execution_id) / 100,
                execution_cost_cap_cents() / 100,
            )
        except Exception:  # noqa: BLE001 — cap unreadable: plain reason
            return 0.0, 0.0

    def _cost_budget_request(self, request):
        """Append the cost-exhausted notice to the one final model call."""
        spent, cap = self._cost_spent_and_cap()
        notice = COST_CAP_FINAL_NOTICE_TEMPLATE.format(spent=spent, cap=cap)
        messages = [
            *list(getattr(request, "messages", None) or []),
            HumanMessage(content=notice),
        ]
        try:
            return request.override(messages=messages)
        except Exception:  # noqa: BLE001 — a request double without override
            return request

    def _cost_stop_response(self):
        """Partial result once the execution cost cap is spent."""
        import json as _json

        spent, cap = self._cost_spent_and_cap()
        self.worker_stop_reason = COST_CAP_STOP_REASON_TEMPLATE.format(
            spent=spent, cap=cap
        )
        summary = f"Stopped: {self.worker_stop_reason}. Partial result."
        last = self._worker_last_text or self._last_model_text
        if last:
            summary += " Last notes: " + last[:2000]
        from langchain.agents.middleware.types import ModelResponse

        if self.worker_budget is not None:
            # Worker shape: the structured result the caller parses.
            payload = {
                "files": list(self.worker_uploaded_files),
                "summary": summary,
                "stop_reason": self.worker_stop_reason,
            }
            return ModelResponse(
                result=[AIMessage(content=_json.dumps(payload, ensure_ascii=False))]
            )
        # Main-agent shape: plain text — this IS the user-visible answer.
        return ModelResponse(result=[AIMessage(content=summary)])

    def _cost_cap_denial(self, tool_name: str, tool_call_id: str):  # -> ToolMessage | None
        """Deny tool calls after the cost-cap final call (group 1)."""
        if not self._cost_final_call_granted or not self._cost_cap_tripped():
            return None
        spent, cap = self._cost_spent_and_cap()
        message = (
            f"Tool '{tool_name}' is blocked: the execution cost budget "
            f"is exhausted (${spent:.2f} spent, cap ${cap:.2f}). Do not "
            "call any more tools; write the final answer from the "
            "results already gathered."
        )
        logger.info(
            "Cost cap denied tool call %s: $%.2f/$%.2f (execution=%s)",
            tool_name,
            spent,
            cap,
            self.execution_id,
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

    def _flush_execution_cost(self) -> None:
        """Record this run's metered USD cost to the daily counters."""
        if not self.execution_id or not self.mission_id:
            return
        try:
            from runtime.llm_cost import LEDGER, record_execution_cost

            if LEDGER.is_flushed(self.execution_id):
                return
            total = LEDGER.total_cents(self.execution_id)
            if total <= 0:
                LEDGER.mark_flushed(self.execution_id)
                return
            record_execution_cost(self.mission_id, total)
            LEDGER.mark_flushed(self.execution_id)
        except Exception as exc:  # noqa: BLE001 — cost flush never breaks a run
            logger.warning(
                "Cost flush failed for execution %s: %s", self.execution_id, exc
            )

    def wrap_model_call(self, request, handler):
        # Group 1: the execution cost cap is checked alongside the
        # worker token budget — whichever hits first stops the run.
        if self._cost_cap_tripped():
            if self.worker_budget is not None:
                # Worker: stop now with the partial result (the caller
                # wraps up through its own final call).
                return self._cost_stop_response()
            if not self._cost_final_call_granted:
                self._cost_final_call_granted = True
                response = handler(self._cost_budget_request(request))
                self._meter_model_cost(response)
                return response
            return self._cost_stop_response()
        if not self._worker_token_cap():
            response = handler(request)
            self._meter_model_cost(response)
            return response
        if self._worker_should_hard_stop():
            return self._worker_stop_response()
        response = handler(self._worker_budget_request(request))
        response = self._worker_after_call(request, response)
        self._meter_model_cost(response)
        return response

    async def awrap_model_call(self, request, handler):
        # Group 1: the execution cost cap is checked alongside the
        # worker token budget — whichever hits first stops the run.
        if self._cost_cap_tripped():
            if self.worker_budget is not None:
                # Worker: stop now with the partial result (the caller
                # wraps up through its own final call).
                return self._cost_stop_response()
            if not self._cost_final_call_granted:
                self._cost_final_call_granted = True
                response = await handler(self._cost_budget_request(request))
                self._meter_model_cost(response)
                return response
            return self._cost_stop_response()
        if not self._worker_token_cap():
            response = await handler(request)
            self._meter_model_cost(response)
            return response
        if self._worker_should_hard_stop():
            return self._worker_stop_response()
        response = await handler(self._worker_budget_request(request))
        response = self._worker_after_call(request, response)
        self._meter_model_cost(response)
        return response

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
        """Async twin of :meth:`before_agent` (Phase F, R9a)."""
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
        """Pure trim plan for :meth:`before_model` (shared sync/async)."""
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
        """Async twin of :meth:`before_model` (Phase D, R9a)."""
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
    def _merge_auto_uploads(self, tool_name: str, result):
        """After a `task` call: upload the worker's leftover output files.

        Runs for a normal worker return and for a budget stop alike
        (both come back as the `task` result). Never raises.
        """
        uploader = self.worker_shared.get("auto_uploader")
        if tool_name != "task" or uploader is None or self.worker_budget is not None:
            return result
        try:
            uploads, errors = uploader.upload_new()
            return self._rewrite_task_result(result, uploads, errors)
        except Exception as exc:  # noqa: BLE001 — auto-upload never breaks a run
            logger.warning("Worker auto-upload failed: %s", exc)
            return result

    async def _amerge_auto_uploads(self, tool_name: str, result):
        uploader = self.worker_shared.get("auto_uploader")
        if tool_name != "task" or uploader is None or self.worker_budget is not None:
            return result
        try:
            import asyncio

            uploads, errors = await asyncio.to_thread(uploader.upload_new)
            return self._rewrite_task_result(result, uploads, errors)
        except Exception as exc:  # noqa: BLE001 — auto-upload never breaks a run
            logger.warning("Worker auto-upload failed: %s", exc)
            return result

    @staticmethod
    def _rewrite_task_result(result, uploads, errors):
        from runtime.worker_upload import merge_into_task_output

        if not uploads and not errors:
            return result
        messages = None
        update = getattr(result, "update", None)
        if isinstance(update, dict):
            messages = update.get("messages")
        elif isinstance(result, ToolMessage):
            messages = [result]
        for message in messages or []:
            if isinstance(message, ToolMessage):
                merged = merge_into_task_output(message.content, uploads, errors)
                if merged is not None:
                    message.content = merged
                    break
                # Plain text is untouched by the merge (pinned) — append links here instead.
                if uploads and isinstance(message.content, str):
                    lines = ["", "Files uploaded:"]
                    for u in uploads:
                        target = u.get("url") or u.get("minio_key") or ""
                        lines.append(
                            f"- {u.get('filename') or 'file'}"
                            + (f": {target}" if target else "")
                        )
                    message.content = message.content + "\n".join(lines)
                    break
        return result

    def _task_with_context(self, request, tool_name: str, tool_input: dict):
        """Append the run's re-dispatch context to a `task` description.

        Only the caller instance (no worker_budget) does this, only for
        `task`, and only once per description (a retried call that
        already carries the block is left as is).
        """
        block = (self.task_context_block or "").strip()
        if tool_name != "task" or not block or self.worker_budget is not None:
            return request, tool_input
        description = str(tool_input.get("description") or "")
        if block in description:
            return request, tool_input
        new_input = dict(tool_input)
        new_input["description"] = f"{description}\n\n{block}" if description else block
        tool_call = dict(request.tool_call or {})
        tool_call["args"] = new_input
        try:
            request = request.override(tool_call=tool_call)
        except Exception:  # noqa: BLE001 — a request without override keeps its args
            return request, tool_input
        return request, new_input

    def _deny_repeated_tool_call(
        self, tool_name: str, tool_input: dict, tool_call_id: str
    ) -> ToolMessage | None:
        """Deny the 3rd+ identical tool call in this run (no-repeat rule)."""
        from runtime.tool_call_enforcement import MAX_IDENTICAL_TOOL_CALLS_PER_RUN

        key = _identical_call_key(tool_name, tool_input)
        total = self.shared_counters.count_identical_call(key)
        if total <= MAX_IDENTICAL_TOOL_CALLS_PER_RUN:
            return None
        logger.info("No-repeat rule denied %s (identical call #%d)", tool_name, total)
        return ToolMessage(
            content=(
                f"Tool '{tool_name}' was already called {total - 1} times with "
                "these exact arguments in this run — the results are already "
                "in the conversation. Do not call it again with these "
                "arguments; use the prior results, change the arguments, "
                "or move on."
            ),
            tool_call_id=tool_call_id,
            status="error",
        )

    def _scheduled_dm_cap(self) -> int:
        """DMs per user per day for scheduled/active runs (default 3)."""
        try:
            from app.config import settings

            return int(
                getattr(settings, "mission_runtime_scheduled_dm_per_user_per_day", 3) or 3
            )
        except Exception:  # noqa: BLE001 — config unreadable: safe default
            return 3

    def _dm_cap_check(
        self, tool_name: str, tool_input: dict, tool_call_id: str
    ) -> tuple[ToolMessage | None, str | None]:
        """Reserve one DM slot for a scheduled/active user DM (or None)."""
        if tool_name not in DM_CAP_SEND_TOOLS:
            return None, None
        if (self.input_data or {}).get("mode") not in SCHEDULED_ACTIVE_MODES:
            return None, None
        receive_type = tool_input.get("receive_id_type")
        if receive_type is None:
            receive_type = "open_id" if tool_name == "lark_send_card" else "chat_id"
        if receive_type not in ("user_id", "open_id"):
            return None, None
        user_id = tool_input.get("receive_id")
        if not isinstance(user_id, str) or not user_id:
            return None, None
        cap = self._scheduled_dm_cap()
        try:
            from runtime.router.pending import broker_redis

            client = broker_redis()
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            key = f"lark:dm_cap:{user_id}:{today}"
            total = int(client.incr(key))
            if total > cap:
                client.decr(key)
                logger.info("DM cap denied %s to %s (%d/%d today)", tool_name, user_id, total, cap)
                return (
                    ToolMessage(
                        content=(
                            f"DM to this user is blocked: the scheduled/active "
                            f"daily cap is {cap} DMs per user and this user "
                            f"already received {cap} today. Do not send more "
                            "DMs to this user today; move on to the next user."
                        ),
                        tool_call_id=tool_call_id,
                        status="error",
                    ),
                    None,
                )
            # Key expires at UTC midnight (reset each send, so a crash
            # between incr and expire cannot strand the key).
            now = datetime.now(timezone.utc)
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
            client.expire(key, int((midnight - now).total_seconds()))
            return None, key
        except Exception as exc:  # noqa: BLE001 — Redis down: fail open
            logger.warning("DM cap check failed open for %s: %s", tool_name, exc)
            return None, None

    def _dm_cap_release(self, key: str) -> None:
        """Give back a reserved DM slot (the send never happened)."""
        try:
            from runtime.router.pending import broker_redis

            broker_redis().decr(key)
        except Exception:  # noqa: BLE001 — release is best-effort
            logger.debug("DM cap release failed for %s", key)

    def _release_pre_call_slots(
        self, tool_name: str, *, cap_reserved: bool, dm_cap_key: str | None
    ) -> None:
        """Return the call-cap / DM slots of a call that did not complete."""
        if cap_reserved:
            self.shared_counters.release_budget_call(tool_name)
        if dm_cap_key:
            self._dm_cap_release(dm_cap_key)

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
        # Group 1: after the cost-cap final call, no more tools.
        denied = self._cost_cap_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied
        request, tool_input = self._task_with_context(request, tool_name, tool_input)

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

        # No-repeat rule + anti-spam DM cap: both deny before the
        # call-cap reservation, so a denied call consumes no slot.
        denied = self._deny_repeated_tool_call(tool_name, tool_input, tool_call_id)
        if denied is not None:
            return denied
        dm_denied, dm_cap_key = self._dm_cap_check(tool_name, tool_input, tool_call_id)
        if dm_denied is not None:
            return dm_denied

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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=False, dm_cap_key=dm_cap_key
                )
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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=False, dm_cap_key=dm_cap_key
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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=cap_reserved, dm_cap_key=dm_cap_key
                )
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
            self._note_worker_tool_result(tool_name, result)
            result = self._merge_auto_uploads(tool_name, result)
        except Exception as exc:  # noqa: BLE001 — tool errors are evidence
            self._release_pre_call_slots(
                tool_name, cap_reserved=cap_reserved, dm_cap_key=dm_cap_key
            )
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
        # Group 7 measurement: search-tool calls per execution.
        if tool_name in SEARCH_TOOL_NAMES:
            self.search_tool_calls += 1
        result_content = result.content if isinstance(result, ToolMessage) else ""
        is_error = isinstance(result, ToolMessage) and result.status == "error"
        if is_error and dm_cap_key:
            self._dm_cap_release(dm_cap_key)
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
        """Async twin of :meth:`wrap_tool_call` (R6 — REQUIRED under"""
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
        # Group 1: after the cost-cap final call, no more tools.
        denied = self._cost_cap_denial(tool_name, tool_call_id)
        if denied is not None:
            return denied
        request, tool_input = self._task_with_context(request, tool_name, tool_input)

        is_mcp = tool_registry.is_mcp_tool(tool_name)

        deferred = sequential_defer_message(
            request,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            sequential_tools=self.sequential_tool_names,
        )
        if deferred is not None:
            return deferred

        # No-repeat rule + anti-spam DM cap: both deny before the
        # call-cap reservation, so a denied call consumes no slot.
        denied = self._deny_repeated_tool_call(tool_name, tool_input, tool_call_id)
        if denied is not None:
            return denied
        dm_denied, dm_cap_key = self._dm_cap_check(tool_name, tool_input, tool_call_id)
        if dm_denied is not None:
            return dm_denied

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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=False, dm_cap_key=dm_cap_key
                )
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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=False, dm_cap_key=dm_cap_key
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
                self._release_pre_call_slots(
                    tool_name, cap_reserved=cap_reserved, dm_cap_key=dm_cap_key
                )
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
            self._note_worker_tool_result(tool_name, result)
            result = await self._amerge_auto_uploads(tool_name, result)
        except Exception as exc:  # noqa: BLE001 — tool errors are evidence
            self._release_pre_call_slots(
                tool_name, cap_reserved=cap_reserved, dm_cap_key=dm_cap_key
            )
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
        # Group 7 measurement: search-tool calls per execution.
        if tool_name in SEARCH_TOOL_NAMES:
            self.search_tool_calls += 1
        result_content = result.content if isinstance(result, ToolMessage) else ""
        is_error = isinstance(result, ToolMessage) and result.status == "error"
        if is_error and dm_cap_key:
            self._dm_cap_release(dm_cap_key)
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
        """Async twin of :meth:`_output_files_stop_status` (Phase F)."""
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
        """Async twin of :meth:`after_model` (Phase F)."""
        status = await self._output_files_stop_status_async()
        return self.after_model(state, runtime, _output_files_status=status)

    # -- SessionEnd (agent run) -----------------------------------------
    def after_agent(self, state, runtime):  # noqa: ARG002 - unused
        if self.subagent_mode:
            return None
        # Group 1: record this run's metered USD cost to the daily
        # counters (once — the worker instance never reaches here).
        self._flush_execution_cost()
        # Group 7 measurement: search-tool calls this execution made
        # (worker instance's own count rides in its worker_usage).
        if self.search_tool_calls:
            logger.info(
                "Search calls this execution: %d (execution %s)",
                self.search_tool_calls,
                self.execution_id,
            )
        context = self._base_context()
        context.reason = "agent_finished"
        decisions = self.registry.dispatch(HookEvent.SESSION_END, context)
        self._record(HookEvent.SESSION_END, decisions)
        return None

    async def aafter_agent(self, state, runtime):  # noqa: ARG002 - unused
        """Async twin of :meth:`after_agent` — delegates to the sync"""
        return self.after_agent(state, runtime)
