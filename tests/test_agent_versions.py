"""Agent versioning (Option C) tests — no live LLM, DB, or MLflow needed.

The Deep Agent node is exercised with the same doubles the middleware /
skills tests use (patched build_deep_agent / run_deep_agent), so the
version path is tested without a model.
"""

import asyncio

import pytest

from app import models
from app.config import settings
from app.core.db import SessionLocal
from app.services import agent_version_service as avs
from app.services import mission_service
from runtime import deep_agent as deep_agent_module
from runtime.deep_agent import DEFAULT_SYSTEM_PROMPT
from runtime.mission_graph import deep_agent_node
from seeds import load_missions

ADMIN_TOOLS = {
    "get_executions", "get_missions",
    "list_agents", "system_health", "save_mission",
    "delete_mission", "dispatch_execution", "cancel_execution",
}


def _registry_tool_count() -> int:
    import runtime.tools  # noqa: F401
    from runtime.tools.registry import registry

    return len(registry.list())


def _seed_agents(db_session):
    load_missions.main()
    return db_session


def test_create_version_idempotent_then_new_on_change(db_session):
    _seed_agents(db_session)  # seed already created v1 for both agents
    db = SessionLocal()
    try:
        same, created = avs.create_version(db, "admin_bot", source="test")
        assert created is False and same.version == 1 and same.is_active
        # The seed YAML writes model: ${LLM_MODEL}, so the snapshot
        # follows settings.llm_model (item 9, 2026-11-11).
        assert same.model == settings.llm_model and same.temperature == 0.0
        assert set(same.allowed_tools) == ADMIN_TOOLS
        assert len(same.tool_manifest) == _registry_tool_count()
        assert len(same.manifest_sha256) == 64
        assert len(avs.list_versions(db, "admin_bot")) == 1

        agent = db.get(models.Agent, "admin_bot")
        agent.temperature = 0.5
        db.commit()
        v2, created3 = avs.create_version(db, "admin_bot", source="test")
        assert created3 is True and v2.version == 2 and v2.is_active
        assert v2.temperature == 0.5
        assert db.get(models.AgentVersion, same.id).is_active is False
        assert avs.get_active_version(db, "admin_bot").version == 2

        # Rollback: activate v1 again.
        back = avs.activate_version(db, "admin_bot", 1)
        assert back.version == 1 and back.is_active
        assert avs.get_active_version(db, "admin_bot").version == 1
        assert avs.get_version(db, "admin_bot", 99) is None
        with pytest.raises(avs.AgentVersionNotFoundError):
            avs.activate_version(db, "admin_bot", 99)
        with pytest.raises(avs.AgentNotFoundError):
            avs.create_version(db, "no_such_agent", source="test")
    finally:
        db.close()


def _fake_agent(monkeypatch, seen):
    def fake_build(tools, system_prompt=None, skills=None, model_config=None,
                   middleware=None, backend=None):
        seen["tools"] = [t.name for t in tools]
        seen["system_prompt"] = system_prompt
        seen["model_config"] = model_config
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None):
        return {
            "summary": "Done.",
            "evidence": [{
                "source": "deep_agent", "kind": "summary",
                "summary": "Done.", "stub": False,
            }],
            "actions_taken": [],
            "errors": [],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)


def test_node_uses_active_version(db_session, monkeypatch):
    _seed_agents(db_session)
    mission = mission_service.get_mission(db_session, "system_admin")
    mission_dict = mission_service.mission_to_dict(mission)
    seen: dict = {}
    _fake_agent(monkeypatch, seen)

    state = {
        "execution_id": "exec-av-1", "mission_id": "system_admin",
        "mission": mission_dict, "input": {"request": "kiểm tra hệ thống"},
        "mode": "autonomous", "plan": [], "evidence": [], "result": None,
        "status": "RUNNING", "errors": [], "notes": [],
    }
    out = asyncio.run(deep_agent_node(state))
    assert out.get("agent_version") == 1
    assert out.get("agent_version_drift") is False
    assert set(seen["tools"]) == ADMIN_TOOLS
    assert seen["model_config"] is not None
    assert seen["model_config"].llm_model == settings.llm_model
    assert seen["model_config"].llm_temperature == 0.0
    # The pinned prompt text (from the agent row), not the registry lookup.
    assert seen["system_prompt"] is not None
    assert "admin bot" in seen["system_prompt"]


# --- No-version prompt resolution (Part 2 fix) ---
#
# The runtime never looks up MLflow for prompts: with no active version
# the node runs the code constant (a copy of the YAML seed text), even
# when the registry is reachable and holds a different prompt. These
# tests fail on the old code (the registry text would win) and pass on
# the new code.


def _no_version_mission(mission_id, agent_id, capabilities):
    return {
        "mission_id": mission_id,
        "agent_id": agent_id,
        "objective": "Test mission.",
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {"type": "object", "properties": {}},
        "execution": {"mode": "autonomous"},
        "capabilities": capabilities,
    }


def _fake_reachable_registry_with_other_text(monkeypatch):
    """Pretend the MLflow registry is up and holds a DIFFERENT prompt."""
    import mlflow.genai as genai

    class _Version:
        template = "REGISTRY TEXT — must never run"
        version = 99

    monkeypatch.setattr("infra.mlflow_setup.is_mlflow_tracing_enabled", lambda: True)
    monkeypatch.setattr(genai, "load_prompt", lambda *a, **k: _Version())


def _no_version_state(mission):
    return {
        "execution_id": "exec-nv-1",
        "mission_id": mission["mission_id"],
        "mission": mission,
        "input": {"asset_id": "O21"},
        "mode": "autonomous",
        "plan": [],
        "evidence": [],
        "result": None,
        "status": "RUNNING",
        "errors": [],
        "notes": [],
    }


def test_build_deep_agent_defaults_to_code_constant(monkeypatch):
    """build_deep_agent() with no prompt uses DEFAULT_SYSTEM_PROMPT."""
    import deepagents

    captured: dict = {}

    def fake_create_deep_agent(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(deepagents, "create_deep_agent", fake_create_deep_agent)
    # No live LLM in tests: the model itself is irrelevant here.
    monkeypatch.setattr(deep_agent_module, "get_chat_model", lambda: object())
    deep_agent_module.build_deep_agent([])
    assert captured["system_prompt"] == DEFAULT_SYSTEM_PROMPT
