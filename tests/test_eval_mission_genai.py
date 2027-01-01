"""scripts/eval_mission.py — GenAI judge routing, scorer failure
handling and fixture-tool registration order.

No LLM, no network, no real key: the judge / ``mlflow.genai`` calls are
mocks, API keys are the literal ``test-key-not-real``, and the tests
run under the conftest env neutralization + socket guard.
"""

from __future__ import annotations

import pandas as pd
import pytest

from infra.config import settings
from scripts import eval_mission as em
from scripts.eval_harness import (
    default_eval_set_path,
    load_eval_set,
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


# --- 4. eval set cases ---------------------------------------------------------


