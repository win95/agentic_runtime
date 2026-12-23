"""Agent seed model follows LLM_MODEL from the environment.

The agent YAMLs write ``model: ${LLM_MODEL}``; the loader expands it
at seed time (env first, then settings.llm_model). A model change in
.env + re-seed must create a new AgentVersion (Option C), not silently
keep the old pinned model.
"""

import pathlib

import pytest

from app.config import settings
from seeds import load_missions

AGENTS_DIR = pathlib.Path(load_missions.__file__).resolve().parent / "agents"


def test_load_agent_file_falls_back_to_settings_without_env(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    data = load_missions.load_agent_file(AGENTS_DIR / "admin_bot.yaml")
    assert data["model"] == settings.llm_model  # default gpt-4o-mini


def test_placeholder_inline_default_syntax(monkeypatch, tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "id: t1\nname: T\nmodel: ${LLM_MODEL:-my-fallback}\n", encoding="utf-8"
    )
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert load_missions.load_agent_file(path)["model"] == "my-fallback"
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-env")
    assert load_missions.load_agent_file(path)["model"] == "gpt-4o-env"


def test_unresolvable_placeholder_raises(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("id: t2\nname: T\nmodel: ${NO_SUCH_VAR_XYZ}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NO_SUCH_VAR_XYZ"):
        load_missions.load_agent_file(path)


