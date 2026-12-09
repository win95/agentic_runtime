"""scripts/eval_mission.py — GenAI judge routing, scorer failure
handling and fixture-tool registration order.

No LLM, no network, no real key: the judge / ``mlflow.genai`` calls are
mocks, API keys are the literal ``test-key-not-real``, and the tests
run under the conftest env neutralization + socket guard.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from app.config import settings
from scripts import eval_mission as em
from scripts.eval_harness import (
    build_active_round_input,
    default_eval_set_path,
    load_eval_set,
    register_fixture_mcp_tools,
)

FAKE_KEY = "test-key-not-real"


def _cfg(**update):
    base = {
        "judge_provider": "",
        "judge_model": "",
        "llm_provider": "litellm",
        "llm_model": "claude-haiku-5-5",
        "anthropic_api_key": FAKE_KEY,
    }
    base.update(update)
    return settings.model_copy(update=base)


# --- 1. judge routing ---------------------------------------------------------


def test_test_env_carries_no_real_keys():
    """The isolation the other tests rely on (conftest NEUTRALIZED_ENV)."""
    import os

    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "LARK_APP_ID",
        "LARK_APP_SECRET",
        "TAVILY_API_KEY",
        "RAG_SERVICE_API_KEY",
        "PLATFORM_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "JUDGE_PROVIDER",
        "JUDGE_MODEL",
    ):
        assert os.environ.get(name, "") == "", name
    assert os.environ["MLFLOW_TRACKING_URI"].startswith("sqlite:///")


def test_judge_defaults_to_the_agents_provider_and_model():
    cfg = _cfg(llm_provider="cloudflare", llm_model="some-other-model")
    out = em.resolve_judge_config(cfg, "anthropic", "claude-haiku-5-5")
    assert out["provider"] == "anthropic"
    assert out["model_uri"] == "anthropic:/claude-haiku-5-5"
    assert out["base_url"] is None
    assert out["env"] == {"ANTHROPIC_API_KEY": FAKE_KEY}
    assert out["missing"] == []
    assert cfg.llm_provider == "cloudflare"  # the global provider is never touched


def test_judge_settings_override_the_agent():
    out = em.resolve_judge_config(
        _cfg(judge_provider="anthropic", judge_model="claude-judge-x"), "litellm", "agent-model"
    )
    assert out["model_uri"] == "anthropic:/claude-judge-x"


def test_anthropic_judge_without_key_is_reported_missing_not_routed_elsewhere():
    out = em.resolve_judge_config(_cfg(anthropic_api_key=""), "anthropic", "claude-haiku-5-5")
    assert out["missing"] == ["ANTHROPIC_API_KEY"]
    assert out["env"] == {}


def test_openai_compatible_judge_uses_the_global_provider(monkeypatch):
    monkeypatch.setattr(em, "judge_base_url", lambda: "http://llm.invalid/v1")
    cfg = _cfg(llm_provider="litellm", llm_api_base="http://llm.invalid", llm_api_key=FAKE_KEY)
    # legacy seed label "openai" = whatever the global provider is
    out = em.resolve_judge_config(cfg, "openai", "gpt-x")
    assert out["model_uri"] == "openai:/gpt-x"
    assert out["base_url"] == "http://llm.invalid/v1"
    assert out["missing"] == []


def test_genai_eval_skips_when_judge_cannot_be_routed(monkeypatch, capsys):
    monkeypatch.setattr(em, "agent_model_provider", lambda mission: ("anthropic", "m"))
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert em.run_genai_eval([], True, "sqlite:///x.db", mission={}, eval_set={}) is None
    assert "SKIPPED" in capsys.readouterr().out


class _FakeResult:
    def __init__(self, df):
        self.result_df = df
        self.run_id = "run-fake"
        self.metrics = {}


def _run_genai(monkeypatch, df):
    """run_genai_eval with mlflow.genai fully mocked; returns (code, judge kwargs)."""
    import mlflow
    import mlflow.genai

    seen: dict = {}

    def fake_make_judge(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(
        em, "agent_model_provider", lambda mission: ("anthropic", "claude-haiku-5-5")
    )
    monkeypatch.setattr(settings, "anthropic_api_key", FAKE_KEY)
    monkeypatch.setattr(mlflow.genai, "make_judge", fake_make_judge)
    monkeypatch.setattr(mlflow.genai, "evaluate", lambda **kw: _FakeResult(df))
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    code = em.run_genai_eval([], True, "sqlite:///x.db", mission={}, eval_set={})
    return code, seen


def _df(judge_values, judge_errors=None, exp_values=(True,)):
    n = len(judge_values)
    data = {
        f"{em.JUDGE_NAME}/value": list(judge_values),
        "meets_expectations/value": list(exp_values) * n
        if len(exp_values) == 1
        else list(exp_values),
    }
    if judge_errors is not None:
        data[f"{em.JUDGE_NAME}/error_message"] = list(judge_errors)
    return pd.DataFrame(data)


def test_genai_eval_builds_the_judge_on_the_anthropic_uri(monkeypatch, capsys):
    code, seen = _run_genai(monkeypatch, _df([True, False]))
    assert code == 0
    assert seen["model"] == "anthropic:/claude-haiku-5-5"
    assert "base_url" not in seen
    out = capsys.readouterr().out
    assert "GenAI eval done" in out
    assert FAKE_KEY not in out


def test_genai_eval_fails_and_does_not_say_done_when_the_judge_only_errors(monkeypatch, capsys):
    df = _df([None, None], ["model not found", "model not found"])
    code, _ = _run_genai(monkeypatch, df)
    out = capsys.readouterr().out
    assert code == 1
    assert "GenAI eval done" not in out
    assert "reply_grounded" in out and "all 2/2 invocations errored" in out
    assert "model not found" in out


def test_genai_eval_fails_when_a_scorer_column_is_missing(monkeypatch, capsys):
    df = pd.DataFrame({"meets_expectations/value": [True]})
    code, _ = _run_genai(monkeypatch, df)
    out = capsys.readouterr().out
    assert code == 1
    assert "GenAI eval done" not in out
    assert "returned no results" in out


# --- 2. scorer result checking ------------------------------------------------


def test_check_genai_scorers_partial_errors_are_reported_not_fatal():
    df = _df([True, None], [float("nan"), "boom"])
    problems, summary = em.check_genai_scorers(df, [em.JUDGE_NAME, "meets_expectations"])
    assert problems == []
    assert summary[em.JUDGE_NAME]["errors"] == 1
    assert summary[em.JUDGE_NAME]["values"] == 1
    assert summary[em.JUDGE_NAME]["mean"] == 1.0


def test_check_genai_scorers_no_rows_is_a_problem():
    problems, _ = em.check_genai_scorers(pd.DataFrame(), ["a"])
    assert problems and "no rows" in problems[0]


# --- 3. fixture tools register before the skill maps load ----------------------


@pytest.fixture()
def eval_set():
    return load_eval_set(default_eval_set_path("agent_lark_me_mission"))


def _unknown_tool_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "names unknown tool" in r.getMessage()]


def test_fixture_mcp_tools_register_before_skill_maps_validate(eval_set, caplog):
    from runtime.skills import load_skills
    from runtime.skills.loader import reset_known_tools_cache

    reset_known_tools_cache()
    with caplog.at_level(logging.WARNING):
        load_skills()
    before = [m for m in _unknown_tool_warnings(caplog) if "'lark_" in m]
    assert any("lark_list_base_tables" in m for m in before)  # the noise being fixed

    caplog.clear()
    registered = register_fixture_mcp_tools(eval_set)
    assert {"lark_list_base_tables", "lark_search_base_records", "lark_list_tasklists"} <= set(
        registered
    )
    with caplog.at_level(logging.WARNING):
        load_skills()
    assert [m for m in _unknown_tool_warnings(caplog) if "'lark_" in m] == []


def test_a_genuinely_unknown_tool_still_warns_after_registration(eval_set, caplog, tmp_path):
    from runtime.skills import load_skills

    register_fixture_mcp_tools(eval_set)
    skill_dir = tmp_path / "typo-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: typo-skill\ndescription: x\nmap:\n  nodes:\n"
        "    - id: n\n      goal: g\n      tools: [lark_list_tasklistz]\n"
        "      terminal: true\n---\n\n# x\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        load_skills(skills_dir=tmp_path)
    assert any("lark_list_tasklistz" in m for m in _unknown_tool_warnings(caplog))


def test_load_mission_registers_fixture_tools_before_seeding(eval_set, monkeypatch):
    import seeds.load_missions as seeds
    from runtime.tools.registry import registry

    seen: dict = {}

    def fake_seed():
        seen["registered"] = registry.get("lark_search_base_records") is not None
        return []

    monkeypatch.setattr(seeds, "main", fake_seed)
    with pytest.raises(SystemExit):  # nothing was seeded, so the mission is not found
        em.load_mission("mission_that_was_not_seeded", eval_set)
    assert seen == {"registered": True}


# --- 4. eval set cases ---------------------------------------------------------


def test_eval_set_covers_calendar_base_active_round_and_cold_start(eval_set):
    names = {c["name"] for c in eval_set["cases"]}
    assert {
        "calendar_query_today",
        "base_query_tables_and_records",
        "active_round_targets_todo",
        "cold_start_single_mission_first_turn",
    } <= names
    for fixture in ("lark_list_base_tables", "lark_search_base_records"):
        assert fixture in eval_set["tool_fixtures"]


def test_active_round_input_targets_the_first_open_todo(eval_set, db_session):
    mission = {
        "mission_id": "agent_lark_me_mission",
        "execution": {"setup_todos": ["generic A"]},
    }
    case = next(c for c in eval_set["cases"] if c["name"] == "active_round_targets_todo")
    round_input, info = build_active_round_input(mission, case, "pytest-session-round")
    assert round_input["mode"] == "active_round"
    assert round_input["chat_id"] == "oc_eval_p2p_0001"
    assert round_input["target_todo_id"] == info["target_todo_id"]
    assert info["open_todos"][0] == case["active_round"]["todos"][0]
    assert info["open_todos"][0] in round_input["message"]
