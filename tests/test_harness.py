"""Declarative mission harness — validation and policy equivalence."""

from __future__ import annotations

from pathlib import Path

import pytest

from runtime.agents.admin import AdminAgent
from runtime.deep_agent import DEFAULT_SYSTEM_PROMPT
from runtime.harness.loader import (
    parse_mission_harness,
)
from runtime.harness.registry import (
    effective_harness,
    reset_harness_cache_for_tests,
)
from runtime.skills.loader import load_skills, select_skills
from seeds import load_missions

BASE = Path(__file__).resolve().parents[1] / "seeds"


@pytest.fixture(autouse=True)
def _fresh_harness_cache():
    reset_harness_cache_for_tests()
    yield
    reset_harness_cache_for_tests()


def test_defaults_validate():
    h = parse_mission_harness(None)
    assert h.security.user_runnable is False
    assert h.flow_subgraph.enabled is False
    assert h.builtin_tools.deny is False
    assert h.context_budget.reclaim_retrieval_for_history is False


def test_deny_requires_message_template():
    with pytest.raises(ValueError, match="deny_message_template"):
        parse_mission_harness({"builtin_tools": {"deny": True}})


def test_harness_rejects_unknown_builtin_keys():
    with pytest.raises(ValueError):
        parse_mission_harness({"builtin_tools": {"deni": True}})


def test_harness_tool_calls_rejects_extra_fields():
    with pytest.raises(ValueError):
        parse_mission_harness({"tool_calls": {"sequential": ["a"], "extra": True}})


def test_harness_output_files_rejects_extra_fields():
    with pytest.raises(ValueError):
        parse_mission_harness({"output_files": {"required": True, "bogus": True}})


def test_harness_output_artifacts_merge_defaults():
    h = parse_mission_harness({"output_artifacts": {"sink": "minio"}})
    assert h.output_artifacts.sink == "minio"
    assert h.output_artifacts.strip_inline is True


def test_harness_output_artifacts_rejects_extra_fields():
    with pytest.raises(ValueError):
        parse_mission_harness({"output_artifacts": {"sink": "none", "bogus": True}})


def test_harness_context_budget_rejects_extra_fields():
    with pytest.raises(ValueError):
        parse_mission_harness(
            {"context_budget": {"reclaim_retrieval_for_history": True, "extra": True}}
        )


def test_harness_sandbox_command_timeout_defaults_and_bounds():
    harness = parse_mission_harness({})
    assert harness.sandbox.command_timeout_seconds == 90
    assert harness.sandbox.command_timeout_max_seconds == 600
    harness = parse_mission_harness({"sandbox": {"command_timeout_seconds": 120}})
    assert harness.sandbox.command_timeout_seconds == 120
    with pytest.raises(ValueError, match="command_timeout_seconds"):
        parse_mission_harness({"sandbox": {"command_timeout_seconds": 0}})
    with pytest.raises(ValueError):
        parse_mission_harness({"sandbox": {"command_timeout_seconds": 90, "extra": True}})
    with pytest.raises(ValueError, match="command_timeout_max_seconds"):
        parse_mission_harness(
            {"sandbox": {"command_timeout_seconds": 200, "command_timeout_max_seconds": 100}}
        )


def test_deny_template_rejects_doubled_braces():
    with pytest.raises(ValueError, match="escaped braces"):
        parse_mission_harness(
            {
                "builtin_tools": {
                    "deny": True,
                    "deny_message_template": "Tool '{{tool_name}}' denied",
                }
            }
        )


def test_deny_template_rejects_invalid_fields():
    with pytest.raises(ValueError, match="only"):
        parse_mission_harness(
            {
                "builtin_tools": {
                    "deny": True,
                    "deny_message_template": "Tool '{other}' denied",
                }
            }
        )


def test_agent_seed_system_prompts_match_class_fallbacks():
    """Agent fallback prompts live on agent classes + seed YAML (no harness Literal)."""
    inv = load_missions.load_agent_file(BASE / "agents" / "fault_investigator.yaml")
    assert inv["system_prompt"] == DEFAULT_SYSTEM_PROMPT
    adm = load_missions.load_agent_file(BASE / "agents" / "admin_bot.yaml")
    assert adm["system_prompt"] == AdminAgent.FALLBACK_SYSTEM_PROMPT


def test_new_agent_skill_slug_uses_removesuffix(tmp_path):
    from scripts.new_agent import scaffold

    paths = scaffold("my_bottle_bot", repo_root=tmp_path)
    assert paths["skill"].parent.name == "my-bottle"


def test_scaffolded_agent_resolves_without_python(tmp_path):
    from scripts.new_agent import scaffold

    paths = scaffold(
        "pytest_demo_bot",
        capability="pytest_demo",
        repo_root=tmp_path,
    )
    reset_harness_cache_for_tests()
    mission = load_missions.load_mission_file(paths["mission"])
    agent = load_missions.load_agent_file(paths["agent"])
    assert agent["id"] == "pytest_demo_bot"
    assert mission["id"] == "pytest_demo_bot_mission"
    h = effective_harness(mission["id"], mission["execution_config"])
    assert h.security.user_runnable is False
    skill_slug = "pytest-demo"
    from runtime.skills import loader as skills_loader

    original = skills_loader.DEFAULT_SKILLS_DIR
    try:
        skills_loader.DEFAULT_SKILLS_DIR = tmp_path / "skills"
        loaded = load_skills()
        names = {s.name for s in loaded}
        assert skill_slug in names
        mission_dict = {
            "mission_id": mission["id"],
            "objective": mission["objective"],
            "execution": mission["execution_config"],
        }
        selected = select_skills(
            mission_dict,
            {"message": "pytest demo request"},
            skills=loaded,
        )
        assert any(s.name == skill_slug for s in selected)
    finally:
        skills_loader.DEFAULT_SKILLS_DIR = original