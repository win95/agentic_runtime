"""Subagent must inherit HookMiddleware + skills (deepagents 0.7.x)."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from infra.config import Settings
from runtime.deep_agent import _subagents_inherit_main_middleware
from runtime.hooks import HookMiddleware, default_registry
from runtime.hooks.middleware import builtin_subagent_hook_names


def test_subagent_excludes_output_files_stop_nudge_config():
    parent = HookMiddleware(
        default_registry(),
        execution_id="e1",
        mission_id="report_mission",
        output_files_required=True,
        sandbox_backend=object(),
        export_run_started_at=1.0,
    )
    sub = HookMiddleware.for_subagent(parent)
    assert sub.output_files_required is False
    assert sub.sandbox_backend is None
    assert sub.export_run_started_at is None
    assert sub._output_files_stop_status() == "skipped"


def test_subagents_spec_includes_subagent_scoped_hook_middleware():
    mw = HookMiddleware(default_registry(), execution_id="e1", mission_id="m1")
    specs = _subagents_inherit_main_middleware([mw], skills=["/skills/"])
    assert specs is not None
    gp = specs[0]
    assert gp["name"] == "general-purpose"
    assert gp.get("skills") == ["/skills/"]
    sub_mw = gp["middleware"][0]
    assert isinstance(sub_mw, HookMiddleware)
    assert sub_mw.subagent_mode is True
    assert "stop_completion" not in sub_mw.registry.handler_names()


def test_subagents_spec_none_without_hook_middleware():
    assert _subagents_inherit_main_middleware([]) is None
    assert _subagents_inherit_main_middleware(None) is None


def test_create_deep_agent_receives_general_purpose_subagents():
    """build_deep_agent wires subagents= when HookMiddleware is present."""
    from runtime import deep_agent as da

    mw = HookMiddleware(default_registry(), execution_id="e1", mission_id="m1")
    seen: dict = {}
    cfg = Settings(
        llm_api_base="http://localhost:4000",
        llm_api_key="test-key",
        llm_model="test-model",
    )

    def fake_create(**kwargs):
        seen.update(kwargs)
        return object()

    with patch("deepagents.create_deep_agent", side_effect=fake_create):
        da.build_deep_agent(
            [],
            middleware=[mw],
            model_config=cfg,
            skills=["/skills/"],
        )

    subagents = seen.get("subagents") or []
    assert subagents and subagents[0]["name"] == "general-purpose"
    assert subagents[0].get("skills") == ["/skills/"]


def test_compiled_create_deep_agent_accepts_gp_spec_with_skills_and_hooks():
    from deepagents import create_deep_agent

    class _BindableFakeModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):  # noqa: ARG002
            return self

    parent = HookMiddleware(default_registry(), execution_id="e-g", mission_id="m1")
    specs = _subagents_inherit_main_middleware([parent], skills=["/skills/"])
    model = _BindableFakeModel(messages=iter([AIMessage(content="done")]))
    agent = create_deep_agent(
        model=model,
        tools=[],
        system_prompt="t",
        middleware=[parent],
        subagents=specs,
        skills=["/skills/"],
    )
    assert specs and specs[0].get("skills") == ["/skills/"]
    assert isinstance(specs[0]["middleware"][0], HookMiddleware)
    assert agent is not None


def test_builtin_subagent_hook_names_derived_from_tool_events():
    names = builtin_subagent_hook_names()
    assert "enforce_layer" in names
    assert "stop_completion" not in names
    assert "retrieval_context" not in names
    assert "validate_input" not in names


