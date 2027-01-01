"""Hooks — lifecycle events for one agent execution (Layer 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.harness.schema import MissionHarness


class HookEvent(str, Enum):
    """Lifecycle events. Values are the Hooks v2 event names."""

    SESSION_START = "SessionStart"
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    SESSION_END = "SessionEnd"
    PERMISSION_REQUEST = "PermissionRequest"
    NOTIFICATION = "Notification"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    POST_TOOL_USE_FAILURE = "PostToolUseFailure"
    PRE_COMPACT = "PreCompact"
    STOP = "Stop"
    SUBAGENT_START = "SubagentStart"
    SUBAGENT_STOP = "SubagentStop"


# Events whose decisions can change what the run does. All others are
# diagnostic: their handlers are called and recorded, but no decision
# they return alters the run.
BEHAVIORAL_EVENTS = frozenset(
    {
        HookEvent.SESSION_START,
        HookEvent.USER_PROMPT_SUBMIT,
        HookEvent.PRE_TOOL_USE,
        HookEvent.POST_TOOL_USE,
        HookEvent.POST_TOOL_USE_FAILURE,
        HookEvent.STOP,
    }
)


@dataclass
class HookContext:
    """Everything a hook handler may need, for one dispatch."""

    execution_id: str = ""
    mission_id: str = ""
    tenant: str = "default"
    agent_id: str = ""
    mission: dict = field(default_factory=dict)
    input: dict = field(default_factory=dict)
    tool_name: str = ""
    tool_input: dict = field(default_factory=dict)
    tool_response: str = ""
    error: str = ""
    reason: str = ""
    messages: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    # Layer enforcement (L2): the run's scope, carried so the
    # enforce_layer hook can decide a tool call without re-resolving
    # the version. Empty allowed_tools means "no version gate" (the
    # pre-versioning fallback) — reads still pass, writes need the
    # gate only when a version is active.
    session_id: str = ""
    allowed_tools: list = field(default_factory=list)
    capabilities: list = field(default_factory=list)
    # The run's agent object, when the dispatcher has one (the
    # mission graph sets it). Hooks read only generic attributes
    # off it — e.g. the set of ids this run created, which
    # guard_destructive_target accepts as a target. None for
    # dispatches without an agent (schedules, session-end, tests).
    agent: object | None = None
    # The run's already-resolved harness model, when the dispatcher
    # has one (the mission graph resolves once per run and passes it
    # through HookMiddleware). Handlers that need a harness flag read
    # it off here instead of re-resolving; None means "load it"
    # (cached per mission) — dispatches without a resolved model
    # (schedules, session-end, tests) keep working unchanged.
    harness: MissionHarness | None = None


@dataclass
class HookDecision:
    """What one handler wants to happen."""

    action: str = "allow"
    message: str = ""
    additional_context: str = ""

    @classmethod
    def allow(cls, message: str = "") -> HookDecision:
        return cls(action="allow", message=message)

    @classmethod
    def deny(cls, message: str) -> HookDecision:
        return cls(action="deny", message=message)

    @classmethod
    def feedback(cls, message: str) -> HookDecision:
        return cls(action="feedback", message=message)

    @classmethod
    def continue_turn(cls, message: str) -> HookDecision:
        return cls(action="continue", message=message)

    @classmethod
    def block(cls, message: str) -> HookDecision:
        return cls(action="block", message=message)
