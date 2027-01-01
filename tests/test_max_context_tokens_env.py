"""MAX_CONTEXT_TOKENS env scaling — local verification only (DO NOT PUSH).

Proves the window in ``runtime/context_budget.py`` follows the
``MAX_CONTEXT_TOKENS`` env var (via ``Settings.max_context_tokens``,
``infra/config.py``) and that every share-based budget rescales with it,
while the fixed caps do not move. No live LLM needed.

How it works: the window is resolved ONCE at import time (see
``_resolve_max_context_tokens``), so each case reloads the module
under a monkeypatched env and the fixture reloads it back to the
default afterwards. Reloading only rebinds this module's constants —
other modules' already-imported ``from ... import X`` bindings keep
their old values within the test process, which is why every
assertion here reads through the reloaded module object.
"""

import importlib

import pytest

from infra.config import Settings


@pytest.fixture()
def reload_window(monkeypatch):
    """Reload context_budget under a patched env; restore default after.

    Yields a ``reload_as(value)`` helper: ``value`` is the env string
    (``None`` = unset). The teardown reloads the module with the env
    var removed, so later tests see the default 256,000 window again.
    """
    import runtime.context_budget as module

    def _reload_as(value):
        if value is None:
            monkeypatch.delenv("MAX_CONTEXT_TOKENS", raising=False)
        else:
            monkeypatch.setenv("MAX_CONTEXT_TOKENS", str(value))
        return importlib.reload(module)

    yield _reload_as
    monkeypatch.delenv("MAX_CONTEXT_TOKENS", raising=False)
    importlib.reload(module)


# --- Settings field ----------------------------------------------------


def test_settings_field_default(monkeypatch):
    monkeypatch.delenv("MAX_CONTEXT_TOKENS", raising=False)
    assert Settings(_env_file=None).max_context_tokens == 256000


def test_settings_field_reads_env(monkeypatch):
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "128000")
    assert Settings(_env_file=None).max_context_tokens == 128000


# --- Default window (no env) — behaviour unchanged ---------------------


def test_default_window_unchanged(reload_window):
    m = reload_window(None)
    assert m.MAX_CONTEXT_TOKENS == 256_000
    assert m.SYSTEM_PROMPT_TOKENS == 8_000
    assert m.TOOL_DEFINITIONS_TOKENS == 16_000
    assert m.SKILLS_TOKENS == 16_000
    assert m.RETRIEVAL_TOKENS == 64_000
    assert m.HISTORY_TOKENS == 64_000
    assert m.LIVE_TURNS_TOKENS == 24_000
    assert m.KV_CACHE_TOKENS_PER_AGENT == 16_000
    assert m.TOTAL_TRIM_TOKENS == 204_800
    assert m.PROMPT_SIDE_TOKENS == 170_048
    assert m.default_max_result_tokens() == 93_750
    assert m.share_string_to_tokens("1/4") == 64_000
    assert m.retrieval_max_chars() == 256_000


# --- Halved window — every share rescales, fixed caps do not move ------


def test_window_128000_scales_every_ratio(reload_window):
    m = reload_window("128000")
    assert m.MAX_CONTEXT_TOKENS == 128_000
    assert m.SYSTEM_PROMPT_TOKENS == 4_000  # 128000 / 32
    assert m.TOOL_DEFINITIONS_TOKENS == 8_000  # 128000 / 16
    assert m.SKILLS_TOKENS == 8_000  # 128000 / 16
    assert m.RETRIEVAL_TOKENS == 32_000  # 128000 / 4
    assert m.HISTORY_TOKENS == 32_000  # 128000 / 4
    assert m.LIVE_TURNS_TOKENS == 12_000  # 128000 * 3/32
    assert m.KV_CACHE_TOKENS_PER_AGENT == 8_000  # 128000 / 16
    assert m.TOTAL_TRIM_TOKENS == 102_400  # 128000 * 4/5
    assert m.PROMPT_SIDE_TOKENS == 86_048  # shares halve; fixed 2,048 input does not
    assert m.default_max_result_tokens() == 46_875  # 128000 * 375/1024
    assert m.share_string_to_tokens("1/4") == 32_000
    assert m.retrieval_max_chars() == 128_000
    # Fixed caps must NOT follow the window.
    assert m.OUTPUT_RESERVE_TOKENS == 8_192
    assert m.EXECUTION_INPUT_TOKENS == 2_048
    assert m.SESSION_HISTORY_TOKENS == 2_048
    assert m.LTM_TOKENS == 512
    assert m.ROUTER_PROMPT_TOKENS == 1_024
    assert m.ROUTER_HISTORY_TOKENS == 307


def test_effective_history_scales_with_window(reload_window):
    m = reload_window("128000")
    mission = {"mission_id": "system_admin", "execution": {}}
    assert m.effective_history_tokens(mission) == 32_000
    reclaim = {
        "mission_id": "agent_analytis_mission",
        "execution": {
            "harness": {"context_budget": {"reclaim_retrieval_for_history": True}}
        },
    }
    assert m.effective_history_tokens(reclaim) == 64_000  # 32000 + 32000


# --- Bad values fail safe to the default, never crash an import --------


def test_invalid_env_falls_back_to_default(reload_window):
    m = reload_window("not-a-number")
    assert m.MAX_CONTEXT_TOKENS == 256_000
    assert m.SYSTEM_PROMPT_TOKENS == 8_000


def test_zero_env_falls_back_to_default(reload_window):
    m = reload_window("0")
    assert m.MAX_CONTEXT_TOKENS == 256_000
    assert m.HISTORY_TOKENS == 64_000
