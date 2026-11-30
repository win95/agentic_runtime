"""Pydantic models for declarative mission harness profiles."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from runtime.harness.validation import validate_deny_message_template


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
    """Structured flow-router subgraph (skill-mapped missions)."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = False


class RouterRuleHarness(BaseModel):
    """One mission-specific routing rule: regex pattern → decision."""

    model_config = ConfigDict(extra="forbid")

    pattern: str
    reply: str | None = None  # fast_answer: canned reply (required then)
    # execute: flow id — must stay null. A regex match may trigger
    # "execute" but never pick the flow (keyword-routing boundary,
    # 2026-11-30); the validator below rejects a non-null value.
    flow: str | None = None


class RouterRulesHarness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fast_answer: list[RouterRuleHarness] = Field(default_factory=list)
    execute: list[RouterRuleHarness] = Field(default_factory=list)


class RouterHarness(BaseModel):
    """Fast pre-worker router (opt-in per mission)."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = False
    hold_seconds: int = 20
    max_pending_turns: int = 5
    max_pending_chars: int = 2000
    prompt_tokens: int = 1024
    route_timeout_seconds: int = 3
    agent_when: list[Literal[
        "ambiguous", "history_reference", "pending_continuation", "semantic_match"
    ]] = Field(default_factory=lambda: [
        "ambiguous", "history_reference", "pending_continuation", "semantic_match",
    ])
    rules: RouterRulesHarness = Field(default_factory=RouterRulesHarness)
    model: str | None = None  # null = use the mission's model
    # Greeting/help patterns live in config, not code: a pattern is a
    # mission rule whose reply is canned text. ``{skill_list}`` in a
    # reply expands to "- <skill>: <description>" lines at runtime.
    greeting_patterns: list[RouterRuleHarness] = Field(default_factory=lambda: [
        RouterRuleHarness(
            pattern=r"^(chào|hello|hi|hey)\b",
            reply="Chào bạn, tôi có thể giúp gì?",
        ),
        RouterRuleHarness(
            pattern=r"^bot (làm được gì|giúp được gì|biết làm gì)",
            reply="Tôi có thể giúp các việc sau:\n{skill_list}\n"
            "Bạn thử mô tả việc cần làm nhé.",
        ),
        RouterRuleHarness(
            pattern=r"^help$",
            reply="Tôi có thể giúp các việc sau:\n{skill_list}\n"
            "Bạn thử mô tả việc cần làm nhé.",
        ),
    ])
    # Words after a greeting that do NOT count as a question on their
    # own ("chào bot" is still a bare greeting, "chào, xem task" is
    # a question). A remainder is substantive only when it still has
    # a word token outside this set.
    greeting_fillers: list[str] = Field(
        default_factory=lambda: ["bot", "bạn", "ơi", "nhé", "nha", "ạ", "à"]
    )
    # Words/phrases that mark a turn as referring to earlier context
    # (§4.3). Matched by word boundary, never by substring ("nó"
    # must not match inside "nói").
    history_reference_words: list[str] = Field(default_factory=lambda: [
        "như đã nói",
        "cái đó",
        "cái này",
        "nó",
        "thêm",
        "nữa",
        "đổi",
        "không phải",
        "ý tôi là",
        "vậy",
        "thế",
    ])
    # Regex extracting a scheduled mode from a flow's ``when`` clause
    # (``mode == <name>``). One capture group = the mode name.
    mode_pattern: str = r"mode\s*==\s*([A-Za-z0-9_]+)"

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
        if not 1 <= self.route_timeout_seconds <= 4:
            raise ValueError(
                "router.route_timeout_seconds must be 1..4 (frame budget is 5s)"
            )
        for rule in self.rules.fast_answer:
            if not (rule.reply or "").strip():
                raise ValueError("router.rules.fast_answer rule needs a reply")
        for rule in self.rules.execute:
            if rule.flow is not None:
                raise ValueError(
                    "router.rules.execute rule must not name a flow "
                    f"({rule.pattern!r} -> {rule.flow!r}): a regex match "
                    "may trigger 'execute' but never pick the flow — "
                    "the flow is chosen by the agent or by the "
                    "in-execution flow router (keyword-routing "
                    "boundary, 2026-11-30)"
                )
        for rule in self.greeting_patterns:
            if not (rule.reply or "").strip():
                raise ValueError("router.greeting_patterns rule needs a reply")
            try:
                re.compile(rule.pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"router.greeting_patterns pattern {rule.pattern!r} "
                    f"does not compile: {exc}"
                ) from exc
        if any(not (word or "").strip() for word in self.history_reference_words):
            raise ValueError("router.history_reference_words must be non-empty")
        if any(not (word or "").strip() for word in self.greeting_fillers):
            raise ValueError("router.greeting_fillers must be non-empty")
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

    # When true, unused retrieval slice (8,024 tok) is added to the history
    # trim budget — for missions that never fill the retrieval block.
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
    max_result_tokens: int = 0
    max_calls: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_budget(self) -> ToolBudgetHarness:
        if self.max_result_tokens < 0:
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
