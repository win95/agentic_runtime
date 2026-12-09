"""Pydantic models for declarative mission harness profiles."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from runtime.context_budget import ROUTER_HISTORY_TOKENS, ROUTER_PROMPT_TOKENS
from runtime.harness.validation import validate_deny_message_template
from runtime.router_budget import (
    FRAME_TIMEOUT_SECONDS,
    ROUTE_TIMEOUT_SECONDS_MAX,
    ROUTE_TIMEOUT_SECONDS_MIN,
)


class SecurityHarness(BaseModel):
    """Who may invoke this mission through authenticated APIs."""

    model_config = ConfigDict(extra="forbid")

    user_runnable: StrictBool = False


class GuestChannelHarness(BaseModel):
    """Public guest chat routing (``POST /guest/chat``)."""

    model_config = ConfigDict(extra="forbid")

    exposes_public_chat: StrictBool = False


class BuiltinToolsHarness(BaseModel):
    """deepagents built-in tool exclusion (model + hook gate)."""

    model_config = ConfigDict(extra="forbid")

    deny: StrictBool = False
    deny_message_template: str | None = None

    @model_validator(mode="after")
    def _validate_builtin(self) -> BuiltinToolsHarness:
        if self.deny:
            if not (self.deny_message_template or "").strip():
                raise ValueError(
                    "builtin_tools.deny is true but deny_message_template is empty"
                )
            validate_deny_message_template(self.deny_message_template)
        return self


class FlowSubgraphHarness(BaseModel):
    """Structured flow-router subgraph (skill-mapped missions).

    The four limits below are ABSOLUTE caps (steps / tool calls /
    pauses / route attempts), so they live in harness config, not in
    window-ratio budgets. Defaults mirror the hard-coded values they
    replaced (runtime/subgraph/flow.py ``MAX_FLOW_STEPS`` /
    ``MAX_TOOL_CALLS_PER_FLOW`` / ``MAX_ROUTE_ATTEMPTS``,
    runtime/mission_graph.py ``MAX_INTERRUPTS_PER_RUN``) — changing
    a default here changes live behaviour, so keep them in sync.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = False
    # Node executions per run (route calls + flow executions).
    max_steps: int = 12
    # Tool calls per flow execution.
    max_tool_calls_per_flow: int = 10
    # Human-in-the-loop pauses per run (free-form branch).
    max_interrupts_per_run: int = 10
    # Route attempts per route node: 1 initial attempt + reprompts.
    # 2 = the old behaviour (one reprompt, then END + clarification).
    max_route_attempts: int = 2

    @model_validator(mode="after")
    def _validate_flow(self) -> FlowSubgraphHarness:
        if self.max_steps < 1:
            raise ValueError("flow_subgraph.max_steps must be >= 1")
        if self.max_tool_calls_per_flow < 0:
            raise ValueError("flow_subgraph.max_tool_calls_per_flow must be >= 0")
        if self.max_interrupts_per_run < 0:
            raise ValueError("flow_subgraph.max_interrupts_per_run must be >= 0")
        if self.max_route_attempts < 1:
            raise ValueError("flow_subgraph.max_route_attempts must be >= 1")
        return self


# Removed in AR-19 (2026-11-30): keyword/regex routing config. The
# fast router model classifies every turn now; these keys fail loudly
# at seed time instead of being silently ignored.
_REMOVED_ROUTER_KEYS = {
    "rules": "regex execute/fast_answer rules",
    "greeting_patterns": "greeting regex patterns",
    "greeting_fillers": "greeting filler words",
    "history_reference_words": "history-reference words",
    "agent_when": "keyword triggers gating the model call",
}

# Canned replies the router model may pick by key (``reply_key``) for a
# fast answer. The model classifies the turn; the text stays config so
# a capability list never promises something the mission cannot do.
# ``{skill_list}`` expands to "- <skill>: <description>" lines.
_DEFAULT_CANNED_REPLIES = {
    "greeting": "Chào bạn, tôi có thể giúp gì?",
    "capabilities": (
        "Tôi có thể giúp các việc sau:\n{skill_list}\n"
        "Bạn thử mô tả việc cần làm nhé."
    ),
}


class RouterHarness(BaseModel):
    """Fast pre-worker router (opt-in per mission).

    Every turn that passes validation and the structural rules (a
    scheduled ``mode``, the pending cap) is classified by one fast
    model call (``model``). There is no keyword/regex routing: when the
    model call fails, times out or returns an invalid decision, the
    router applies the two-tier fail-open (D1, mission_runtime phase
    1): mission already determined by the rules (mode/binding/flush)
    → ``fallback_decision`` (config, not a keyword match); mission
    not determined → ``clarify``, never execute (a configured
    ``hold`` fallback still holds).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = False
    hold_seconds: int = 20
    max_pending_turns: int = 5
    max_pending_chars: int = 2000
    # Router prompt budget: a FIXED cap (ROUTER_PROMPT_TOKENS =
    # 1,024 — runtime/context_budget.py), NOT a window share: the
    # router must stay small and fast whatever the window. A mission
    # may override it; the validator below keeps prompt_tokens >= 256.
    prompt_tokens: int = ROUTER_PROMPT_TOKENS
    # Session history in the router prompt: the last N turns, rendered
    # compactly (user message + outcome), capped at this many tokens.
    # 0 turns / 0 tokens = no history for the router (the deep agent
    # keeps its own, larger history budget).
    history_turns: int = 3
    # ~30% of the prompt budget (307 at 1,024 — sấp sỉ, +7 so với 300
    # cũ); fixed like prompt_tokens, NOT a window share.
    history_tokens: int = ROUTER_HISTORY_TOKENS
    route_timeout_seconds: int = 3
    # Router model. null = ``settings.router_llm_model`` (env
    # ROUTER_LLM_MODEL) when set, else the mission agent's model.
    model: str | None = None
    # Decision when the model gives no usable answer AND the mission
    # is already determined (tier (b) of the two-tier fail-open, D1).
    # ``execute`` lets the deep agent handle the turn (never drops it);
    # ``hold`` buffers it for the flush. When the mission is NOT
    # determined the turn clarifies instead (tier (a)) — except a
    # configured ``hold``, which still holds.
    fallback_decision: Literal["execute", "hold"] = "execute"
    canned_replies: dict[str, str] = Field(
        default_factory=lambda: dict(_DEFAULT_CANNED_REPLIES)
    )
    # Regex extracting a scheduled mode from a flow's ``when`` clause
    # (``mode == <name>``) in the skill map. Parses skill config, never
    # the user's text. One capture group = the mode name.
    mode_pattern: str = r"mode\s*==\s*([A-Za-z0-9_]+)"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_keys(cls, data):
        if isinstance(data, dict):
            removed = sorted(key for key in data if key in _REMOVED_ROUTER_KEYS)
            if removed:
                detail = ", ".join(
                    f"{key} ({_REMOVED_ROUTER_KEYS[key]})" for key in removed
                )
                raise ValueError(
                    f"router: removed keys {detail} — keyword routing was "
                    "replaced by the fast model's classification (AR-19); "
                    "use router.model, router.canned_replies and "
                    "router.fallback_decision instead"
                )
        return data

    @model_validator(mode="after")
    def _validate_router(self) -> RouterHarness:
        if not 1 <= self.hold_seconds <= 300:
            raise ValueError("router.hold_seconds must be 1..300")
        if self.max_pending_turns < 1:
            raise ValueError("router.max_pending_turns must be >= 1")
        if self.max_pending_chars < 0:
            raise ValueError("router.max_pending_chars must be >= 0")
        if self.prompt_tokens < 256:
            raise ValueError("router.prompt_tokens must be >= 256")
        if self.history_turns < 0:
            raise ValueError("router.history_turns must be >= 0")
        if not 0 <= self.history_tokens < self.prompt_tokens:
            raise ValueError(
                "router.history_tokens must be >= 0 and below router.prompt_tokens"
            )
        if not (
            ROUTE_TIMEOUT_SECONDS_MIN
            <= self.route_timeout_seconds
            <= ROUTE_TIMEOUT_SECONDS_MAX
        ):
            raise ValueError(
                "router.route_timeout_seconds must be "
                f"{ROUTE_TIMEOUT_SECONDS_MIN}..{ROUTE_TIMEOUT_SECONDS_MAX} "
                f"(frame budget is {FRAME_TIMEOUT_SECONDS:g}s)"
            )
        if self.model is not None and not self.model.strip():
            raise ValueError("router.model must be null or a model name")
        for key, reply in self.canned_replies.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", key or ""):
                raise ValueError(
                    f"router.canned_replies key {key!r} must be snake_case"
                )
            if not (reply or "").strip():
                raise ValueError(f"router.canned_replies[{key!r}] is empty")
        try:
            compiled_mode = re.compile(self.mode_pattern)
        except re.error as exc:
            raise ValueError(
                f"router.mode_pattern does not compile: {exc}"
            ) from exc
        if compiled_mode.groups != 1:
            raise ValueError(
                "router.mode_pattern must have exactly one capture group "
                "(the mode name)"
            )
        return self


class GuestOutputHarness(BaseModel):
    """Synthetic guest reply / confirmation tools in the registry."""

    model_config = ConfigDict(extra="forbid")

    register_reply_tools: StrictBool = False
    capability: str | None = None

    @model_validator(mode="after")
    def _require_capability(self) -> GuestOutputHarness:
        if self.register_reply_tools and not (self.capability or "").strip():
            raise ValueError(
                "guest_output.capability is required when register_reply_tools is true"
            )
        return self


class NotificationsHarness(BaseModel):
    """Slack notification scope (opt-in per mission).

    When true, a SUCCEEDED execution of this mission notifies Slack
    when its output reports a non-empty ``actions_taken`` list — the
    "admin action" scope (tran's choice, 2026-11-11). Failures notify
    for every mission regardless of this flag.

    ``lark_failure_notice`` is the same opt-in shape for the Lark
    failure notice (D-LARK-16): when true, a FAILED execution of this
    mission sends one short error message into the Lark chat it came
    from. The notifier additionally checks the mission id, so the
    flag alone on another mission cannot send Lark messages.
    """

    model_config = ConfigDict(extra="forbid")

    notify_admin_actions: StrictBool = False
    lark_failure_notice: StrictBool = False


class ContextBudgetHarness(BaseModel):
    """Optional context-window reallocations (opt-in per mission)."""

    model_config = ConfigDict(extra="forbid")

    # When true, unused retrieval slice (64,000 tok at the 256,000
    # window) is added to the history trim budget — for missions that
    # never fill the retrieval block.
    reclaim_retrieval_for_history: StrictBool = False


class ToolCallsHarness(BaseModel):
    """Per-mission tool invocation policy."""

    model_config = ConfigDict(extra="forbid")

    # Tools in this list must not run in parallel within one model message.
    sequential: list[str] = Field(default_factory=list)


class ToolBudgetHarness(BaseModel):
    """Shared execution budget for web tool results (opt-in)."""

    model_config = ConfigDict(extra="forbid")

    tools: list[str] = Field(default_factory=list)
    # None = derive from the window ratio (TOOL_RESULT_SHARE in
    # runtime/context_budget.py — ~36.6% of the window, 93,750 tokens at
    # 256,000); 0 = budget disabled; > 0 = explicit per-mission override.
    # The shared defaults file deliberately does NOT pin this key, so an
    # omitted mission value stays None instead of merging to 0.
    max_result_tokens: int | None = None
    max_calls: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_budget(self) -> ToolBudgetHarness:
        if self.max_result_tokens is not None and self.max_result_tokens < 0:
            raise ValueError("tool_budget.max_result_tokens must be >= 0")
        for name, cap in self.max_calls.items():
            if not (name or "").strip():
                raise ValueError("tool_budget.max_calls keys must be non-empty")
            if cap < 0:
                raise ValueError(f"tool_budget.max_calls[{name!r}] must be >= 0")
        return self


class SandboxHarness(BaseModel):
    """OpenSandbox command and lifetime policy for sandbox missions."""

    model_config = ConfigDict(extra="forbid")

    command_timeout_seconds: int = 90
    command_timeout_max_seconds: int = 600

    @model_validator(mode="after")
    def _validate_timeout(self) -> SandboxHarness:
        if self.command_timeout_seconds < 1:
            raise ValueError("sandbox.command_timeout_seconds must be >= 1")
        if self.command_timeout_max_seconds < 1:
            raise ValueError("sandbox.command_timeout_max_seconds must be >= 1")
        if self.command_timeout_max_seconds > 7200:
            raise ValueError("sandbox.command_timeout_max_seconds must be <= 7200")
        if self.command_timeout_seconds > self.command_timeout_max_seconds:
            raise ValueError(
                "sandbox.command_timeout_seconds must be <= command_timeout_max_seconds"
            )
        return self


class OutputFilesHarness(BaseModel):
    """Sandbox report export expectations (opt-in per mission)."""

    model_config = ConfigDict(extra="forbid")

    # When true, ``stop_completion`` nudges the agent to write top-level
    # report files under ``/output`` before finishing (sandbox + marker only).
    required: StrictBool = False


class OutputArtifactsHarness(BaseModel):
    """Where sandbox ``output.files`` payloads are stored after a run."""

    model_config = ConfigDict(extra="forbid")

    sink: Literal["none", "minio"] = "none"
    # Drop inline ``content`` from each file entry after a successful upload.
    strip_inline: StrictBool = True
    # When upload fails, keep inline ``content`` and mark storage as inline.
    inline_fallback: StrictBool = True


class LoopHarness(BaseModel):
    """One recurring activation of a mission, declared in its harness.

    Each loop materializes into one ``Schedule`` row at seed time
    (``id`` becomes ``Schedule.id``). The harness only declares WHEN
    and WITH WHAT INPUT a mission re-runs; the loop's ``input`` is
    what the agent reads at run time (``execution_input``) — the
    harness itself is invisible to the agent.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    cron: str
    input: dict = Field(default_factory=dict)
    enabled: StrictBool = False
    description: str | None = None
    # Top-level ``input`` keys the operator owns after the first seed:
    # on re-seed the stored Schedule.input_data value wins over the
    # YAML one (same rule as ``enabled``). The YAML value is only the
    # initial default for a fresh row. Example: ``[recipients]`` keeps
    # a recipients choice PATCHed via the schedules API.
    preserve_input_keys: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_preserve_keys(self) -> LoopHarness:
        for key in self.preserve_input_keys:
            if key not in self.input:
                raise ValueError(
                    f"loop {self.id!r}: preserve_input_keys names {key!r}, "
                    "which is not a key of its input (the YAML must still "
                    "give the initial value)"
                )
        return self


class MissionHarness(BaseModel):
    """Effective harness for one mission (merged with defaults).

    ``version`` is the harness schema version this code understands
    (current: 1). It travels YAML -> DB through ``model_dump`` at seed
    time, so a stored row records which schema wrote it. Rows/YAML
    without ``version`` are read as 1 (backward compatible, no
    migration). The seed/load path is strict: an unknown version (or
    unknown field) fails fast. The runtime read path is lenient
    (see ``parse_mission_harness_lenient``): unknown fields are
    ignored with a once-per-process warning and unknown versions are
    warned about once, then the known version-1 fields are read —
    a newer row must never kill a run on older code.
    """

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    security: SecurityHarness = Field(default_factory=SecurityHarness)
    guest_channel: GuestChannelHarness = Field(default_factory=GuestChannelHarness)
    builtin_tools: BuiltinToolsHarness = Field(default_factory=BuiltinToolsHarness)
    flow_subgraph: FlowSubgraphHarness = Field(default_factory=FlowSubgraphHarness)
    router: RouterHarness = Field(default_factory=RouterHarness)
    guest_output: GuestOutputHarness = Field(default_factory=GuestOutputHarness)
    notifications: NotificationsHarness = Field(default_factory=NotificationsHarness)
    context_budget: ContextBudgetHarness = Field(default_factory=ContextBudgetHarness)
    output_files: OutputFilesHarness = Field(default_factory=OutputFilesHarness)
    output_artifacts: OutputArtifactsHarness = Field(
        default_factory=OutputArtifactsHarness
    )
    tool_calls: ToolCallsHarness = Field(default_factory=ToolCallsHarness)
    tool_budget: ToolBudgetHarness = Field(default_factory=ToolBudgetHarness)
    sandbox: SandboxHarness = Field(default_factory=SandboxHarness)
    loops: list[LoopHarness] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_loops(self) -> MissionHarness:
        seen: set[str] = set()
        for loop in self.loops:
            if not loop.id.strip():
                raise ValueError("harness.loops[].id must be non-empty")
            if loop.id in seen:
                raise ValueError(
                    f"duplicate loop id {loop.id!r} in harness.loops"
                )
            seen.add(loop.id)
        return self


class AgentHarness(BaseModel):
    """Agent seed metadata — prompt fallback identity for drift checks."""

    model_config = ConfigDict(extra="forbid")

    system_prompt_fallback: Literal["default", "admin", "seed"] | None = None
