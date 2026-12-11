"""BaseAgent — the shared core every agent inherits (plan §3.2, §8.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from runtime.grounding_config import GroundingConfig


@dataclass
class AgentDefinition:
    """One agent definition, in MDA ``define_deep_agent`` vocabulary."""

    name: str
    instructions: str | None = None
    model_config: Any = None
    skills: list | None = None
    tools: list = field(default_factory=list)
    middleware: list | None = None
    backend: Any = None
    subagents: list | None = None
    interrupt_on: Any = None
    checkpointer: Any = None
    response_format: Any = None
    context_schema: Any = None


class BaseAgent:
    """Thin wrapper + override points around the existing assembly chain."""

    agent_id: str = ""
    # Grounding sources for this agent's guest replies (Phase 4). The
    # default is empty — no quote/policy grounding — and only a
    # subclass that declares its sources (HotelAgent) gets it.
    grounding_config: GroundingConfig = GroundingConfig()
    # deepagents built-in tool names this agent never uses and that
    # are hidden from its model (and rejected at the call boundary).
    # Default empty = every built-in stays visible, so agents that
    # rely on them (e.g. fault_analysis's sandbox ``execute``) are
    # unchanged. Per agent CLASS, not per mission harness: it needs
    # no reseed, and ``builtin_tools.deny`` (hotel) still hides all.
    hidden_builtin_tools: frozenset[str] = frozenset()

    def __init__(self, agent_id: str, mission: dict, agent_version: Any = None):
        self.agent_id = agent_id
        self.mission = mission
        self.agent_version = agent_version
        # This run's execution input (set by the Mission Graph right
        # after resolve_agent, before the tool list is built). Agents
        # whose scope policy needs the input — LarkAgent checks tool
        # calls against input["chat_id"] — read it here. Empty until
        # the graph sets it; a policy that needs input must treat an
        # empty input as "nothing is in scope" (fail-closed).
        self.execution_input: dict = {}

    @property
    def name(self) -> str:
        """The MDA static name — the agent id."""
        return self.agent_id

    def definition(
        self,
        *,
        tools: list,
        instructions: str | None = None,
        skills: list | None = None,
        model_config: Any = None,
        middleware: list | None = None,
        backend: Any = None,
        subagents: list | None = None,
        interrupt_on: Any = None,
        checkpointer: Any = None,
        response_format: Any = None,
        context_schema: Any = None,
    ) -> AgentDefinition:
        """Build this run's definition from the node's computed values."""
        return AgentDefinition(
            name=self.agent_id,
            instructions=instructions,
            model_config=model_config,
            skills=skills,
            tools=tools,
            middleware=middleware,
            backend=backend,
            subagents=subagents,
            interrupt_on=interrupt_on,
            checkpointer=checkpointer,
            response_format=response_format,
            context_schema=context_schema,
        )

    def compile(self, definition: AgentDefinition, build_fn: Any = None):
        """Compile the definition into a deep agent — the single place"""
        if build_fn is None:
            from runtime.deep_agent import build_deep_agent

            build_fn = build_deep_agent
        # The always-passed kwargs mirror what deep_agent_node used to
        # build by hand: tools, system_prompt, skills, middleware and
        # backend are always present (even None — doubles and the
        # sandbox wiring tests read them by key). The rest are only
        # added when configured, so older build_deep_agent doubles
        # (fixed signatures) keep working on the common path.
        kwargs: dict[str, Any] = {
            "tools": definition.tools,
            "system_prompt": definition.instructions,
            "skills": definition.skills,
            "middleware": definition.middleware,
            "backend": definition.backend,
        }
        for key, value in (
            ("model_config", definition.model_config),
            ("interrupt_on", definition.interrupt_on),
            ("checkpointer", definition.checkpointer),
            ("response_format", definition.response_format),
            # Worker subagent (agent_lark_worker, B3): a CompiledSubAgent
            # rides in definition.subagents; forwarded only when a worker
            # is declared, so missions without one keep the old call shape.
            ("extra_subagents", definition.subagents),
        ):
            if value is not None:
                kwargs[key] = value
        return build_fn(**kwargs)

    def capability_builder(self, capability: str):
        """The subgraph builder for one capability name, or None."""
        from runtime.agents.registry import resolve_capability

        return resolve_capability(capability)

    # -- Override points (Phase 2 + 3) -----------------------------------
    # The default is "no policy": the agent does not scope tools and
    # its write pipelines are the generic engine as-is. Subclasses
    # override the pieces that are theirs (hotel scope, room rates,
    # guest-facing wording) — the core never names them.

    def scope_tool(self, tool, session_id: str, mission_id: str = ""):
        """Wrap one tool with this agent's data-scope policy."""
        return tool

    def reconcile_outcome(self, outcome: dict) -> str | None:
        """Align the run's answer with what was actually delivered.

        Agents whose replies go out through their own tools (LarkAgent)
        override this so the stored answer — and so the session history
        — is what the user received, not what the model claims. The
        default changes nothing and returns no note.
        """
        return None

    def confirm_tool_name(self, pipeline_id: str) -> str:
        """The confirm tool's name for one pipeline — pipeline-id-based."""
        return f"confirm_{pipeline_id}"

    confirm_tool_description = (
        "Record that the quoted write pipeline was explicitly confirmed "
        "in this conversation. Call once after confirmation, before the "
        "write step runs."
    )

    def confirm_tool(self, session_id: str, pipeline_id: str):
        """The session-scoped confirm tool for one pipeline."""
        from runtime.write_pipeline_runner import (
            ensure_confirm_tool_registered,
            make_confirm_tool,
        )

        tool_name = self.confirm_tool_name(pipeline_id)
        ensure_confirm_tool_registered(tool_name, self.confirm_tool_description)
        return make_confirm_tool(
            session_id, pipeline_id, tool_name, self.confirm_tool_description
        )

    def write_pipeline(
        self,
        pipeline,
        *,
        session_id: str,
        execution_id: str,
        tools_by_name: dict,
        session_turns: int,
    ):
        """Run one pipeline's automated write (generic engine as-is)."""
        from runtime.write_pipeline_runner import try_automated_write

        return try_automated_write(
            pipeline,
            session_id=session_id,
            execution_id=execution_id,
            tools_by_name=tools_by_name,
            session_turns=session_turns,
            agent=self,
        )

    async def awrite_pipeline(
        self,
        pipeline,
        *,
        session_id: str,
        execution_id: str,
        tools_by_name: dict,
        session_turns: int,
    ):
        """Async twin of :meth:`write_pipeline` (Phase F)."""
        from runtime.write_pipeline_runner import atry_automated_write

        return await atry_automated_write(
            pipeline,
            session_id=session_id,
            execution_id=execution_id,
            tools_by_name=tools_by_name,
            session_turns=session_turns,
            agent=self,
        )

    # -- Override points (Phase 4 + 5) -----------------------------------
    # Guest channel + prompt fallback. Both used to be hardcoded in
    # the shared modules (flow compiler, harness registry); the agent
    # now declares them and the modules only read the declaration.

    def guest_reply_tool(self):
        """The reply_to_guest tool for this agent's flows, or None."""
        execution = self.mission.get("execution") or {}
        guest_output = (execution.get("harness") or {}).get("guest_output") or {}
        if not guest_output:
            guest_output = execution.get("guest_output") or {}
        if not guest_output.get("register_reply_tools"):
            return None
        from runtime.guest_output import guest_reply_tool as _guest_reply_tool

        return _guest_reply_tool()

    def fallback_system_prompt(self) -> str:
        """Prompt when no AgentVersion exists — the seed YAML text."""
        if not self.agent_id:
            return ""
        from pathlib import Path

        import yaml

        path = (
            Path(__file__).resolve().parents[2]
            / "seeds"
            / "agents"
            / f"{self.agent_id}.yaml"
        )
        if not path.is_file():
            return ""
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 — a broken seed file is not fatal
            return ""
        prompt = data.get("system_prompt")
        return prompt if isinstance(prompt, str) and prompt.strip() else ""
