"""Seed refuses an agent with an empty model (no DB, no network).

An empty model would be pinned on the new AgentVersion and fail every
execution with "missing LLM_MODEL" (seen live: v11 with LLM_MODEL= in
.env), so load_agent_file must fail at seed time instead.
"""

from __future__ import annotations

import pytest

from seeds import load_missions

AGENT_YAML = """\
id: demo_agent
name: Demo
provider: openai
model: ${LLM_MODEL}
system_prompt: hi
allowed_tools: []
"""


@pytest.fixture
def agent_file(tmp_path):
    path = tmp_path / "demo_agent.yaml"
    path.write_text(AGENT_YAML, encoding="utf-8")
    return path


def test_empty_model_is_refused(agent_file, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setattr(load_missions.settings, "llm_model", "")
    with pytest.raises(ValueError, match="demo_agent: model is empty"):
        load_missions.load_agent_file(agent_file)


def test_blank_model_is_refused(agent_file, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "   ")
    monkeypatch.setattr(load_missions.settings, "llm_model", "")
    with pytest.raises(ValueError, match="model is empty"):
        load_missions.load_agent_file(agent_file)


def test_model_comes_from_env(agent_file, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "provider.model-x:0")
    monkeypatch.setattr(load_missions.settings, "llm_model", "")
    assert load_missions.load_agent_file(agent_file)["model"] == "provider.model-x:0"


def test_settings_model_is_the_fallback(agent_file, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr(load_missions.settings, "llm_model", "fallback-model")
    assert load_missions.load_agent_file(agent_file)["model"] == "fallback-model"
