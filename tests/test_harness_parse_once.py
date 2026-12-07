"""Harness parse-once per run (Plan B step 2) — local-only tests.

The deep-agent node resolves the run's harness ONCE and passes the
model down (``harness=`` kwargs / ``HookContext.harness`` /
``HookMiddleware.harness``); helpers must not re-resolve it. These
tests count, on a real ``deep_agent_node`` run (fake agent, no LLM),
both the harness *parses* and the ``effective_harness`` *calls*.

Measurement method (same before and after the rewiring):
- ``_counting`` wraps the two parse entry points in both modules
  (``runtime.harness.loader.parse_mission_harness`` — strict, seed
  path — and ``parse_mission_harness_lenient`` in loader + registry)
  and ``runtime.harness.registry.effective_harness`` itself, counting
  calls and delegating to the originals. Seed loading happens BEFORE
  the counters are installed, and the harness caches are reset, so
  the counts cover exactly one cold node run.
- Measured 2026-11-27 (before the rewiring, code at step 1):
  one ``deep_agent_node`` run on ``system_admin`` parsed the harness
  exactly 1 time already (step-1 snapshot memo + per-mission cache),
  but called ``effective_harness`` 5 times (use_flow_subgraph,
  the 576 resolve, harness_requires_output_files,
  effective_history_tokens, builtin_tools_exclusion). After step 2
  the same run parses 1 time AND calls ``effective_harness`` 1 time.
- The validate node (``_allowed_tool_names``) is NOT in this run: it
  is a separate node with no access to the run's resolved model, so
  it still loads through the per-mission cache — 0 extra parses
  in-run. It threads ``harness=`` through for callers that have one.
"""

from __future__ import annotations
import asyncio

import pytest

from runtime.harness import loader as loader_mod
from runtime.harness import registry as registry_mod
from runtime.harness.loader import parse_mission_harness_lenient
from runtime.harness.registry import (
    effective_harness,
    harness_requires_output_files,
    mission_denies_builtin_tools,
    reset_harness_cache_for_tests,
    use_flow_subgraph_harness,
)
from runtime.hooks import HookContext, HookMiddleware, default_registry
from runtime.hooks.builtin import deny_builtin_tools, limit_large_report_write


@pytest.fixture(autouse=True)
def _fresh_harness_state():
    reset_harness_cache_for_tests()
    loader_mod.reset_lenient_warnings_for_tests()
    yield
    reset_harness_cache_for_tests()
    loader_mod.reset_lenient_warnings_for_tests()


class _Counters:
    def __init__(self):
        self.parses = 0
        self.effective_calls = 0

    def reset(self):
        self.parses = 0
        self.effective_calls = 0


def _counting(monkeypatch):
    """Count harness parses + effective_harness calls from here on."""
    counters = _Counters()
    orig_strict = loader_mod.parse_mission_harness
    orig_lenient_loader = loader_mod.parse_mission_harness_lenient
    orig_lenient_registry = registry_mod.parse_mission_harness_lenient
    orig_effective = registry_mod.effective_harness
    orig_effective_async = registry_mod.effective_harness_async

    def _strict(*args, **kwargs):
        counters.parses += 1
        return orig_strict(*args, **kwargs)

    def _lenient_loader(*args, **kwargs):
        counters.parses += 1
        return orig_lenient_loader(*args, **kwargs)

    def _lenient_registry(*args, **kwargs):
        counters.parses += 1
        return orig_lenient_registry(*args, **kwargs)

    def _effective(*args, **kwargs):
        counters.effective_calls += 1
        return orig_effective(*args, **kwargs)

    async def _effective_async(*args, **kwargs):
        # Phase D (local-only): deep_agent_node resolves the harness
        # via effective_harness_async now; count it on the same
        # counter so the "1 parse, 1 call" assertion still holds.
        counters.effective_calls += 1
        return await orig_effective_async(*args, **kwargs)

    monkeypatch.setattr(loader_mod, "parse_mission_harness", _strict)
    monkeypatch.setattr(loader_mod, "parse_mission_harness_lenient", _lenient_loader)
    monkeypatch.setattr(registry_mod, "parse_mission_harness_lenient", _lenient_registry)
    monkeypatch.setattr(registry_mod, "effective_harness", _effective)
    monkeypatch.setattr(registry_mod, "effective_harness_async", _effective_async)
    return counters


def _fake_agent(monkeypatch, seen):
    from runtime import deep_agent as deep_agent_module

    def fake_build(
        tools, system_prompt=None, skills=None, model_config=None, middleware=None, backend=None
    ):
        seen["tools"] = [t.name for t in tools]
        seen["system_prompt"] = system_prompt
        seen["model_config"] = model_config
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None):
        return {
            "summary": "Done.",
            "evidence": [
                {
                    "source": "deep_agent",
                    "kind": "summary",
                    "summary": "Done.",
                    "stub": False,
                }
            ],
            "actions_taken": [],
            "errors": [],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)


def _seed_system_admin(db_session):
    from app.services import mission_service
    from seeds import load_missions

    load_missions.main()
    mission = mission_service.get_mission(db_session, "system_admin")
    return mission_service.mission_to_dict(mission)


def test_deep_agent_node_resolves_harness_once(db_session, monkeypatch):
    """One real node run: 1 parse, 1 effective_harness call."""
    from runtime.mission_graph import deep_agent_node

    mission_dict = _seed_system_admin(db_session)
    seen: dict = {}
    _fake_agent(monkeypatch, seen)
    counters = _counting(monkeypatch)
    reset_harness_cache_for_tests()

    state = {
        "execution_id": "exec-parse-once-1",
        "mission_id": "system_admin",
        "mission": mission_dict,
        "input": {"request": "kiểm tra hệ thống"},
        "mode": "autonomous",
        "plan": [],
        "evidence": [],
        "result": None,
        "status": "RUNNING",
        "errors": [],
        "notes": [],
    }
    out = asyncio.run(deep_agent_node(state))
    assert out.get("agent_version") == 1
    assert counters.parses == 1, f"parses={counters.parses}"
    assert counters.effective_calls == 1, f"effective_harness calls={counters.effective_calls}"


def test_helpers_with_harness_do_not_reload(db_session, monkeypatch):
    """The in-run helper chain, given the resolved model, parses 0
    more times and calls effective_harness 0 more times."""
    from runtime.context_budget import HISTORY_TOKENS, effective_history_tokens
    from runtime.deep_agent import (
        allowed_builtin_tool_names,
        builtin_tools_exclusion,
    )
    from runtime.subgraph.flow import use_flow_subgraph

    mission_dict = _seed_system_admin(db_session)
    execution = mission_dict.get("execution") or {}
    counters = _counting(monkeypatch)
    reset_harness_cache_for_tests()
    harness = effective_harness("system_admin", execution)
    assert counters.parses == 1
    counters.reset()

    assert harness_requires_output_files("system_admin", execution, harness=harness) is False
    assert mission_denies_builtin_tools("system_admin", execution, harness=harness) is False
    assert use_flow_subgraph_harness("system_admin", ["x"], execution, harness=harness) is False
    assert use_flow_subgraph("system_admin", ["x"], execution, harness=harness) is False
    assert effective_history_tokens(mission_dict, harness=harness) == HISTORY_TOKENS
    assert allowed_builtin_tool_names("system_admin", execution, harness=harness)
    assert builtin_tools_exclusion("system_admin", execution, harness=harness) is None
    assert counters.parses == 0, f"parses={counters.parses}"
    assert counters.effective_calls == 0, f"effective_harness calls={counters.effective_calls}"


def test_hook_middleware_carries_harness_to_subagent(monkeypatch):
    """HookMiddleware(harness=...) puts it on every HookContext, and
    for_subagent propagates it — hook handlers then read the model
    instead of re-resolving."""
    harness = parse_mission_harness_lenient(
        {"builtin_tools": {"deny": True, "deny_message_template": "Tool '{tool_name}' denied"}},
        source="test",
    )
    counters = _counting(monkeypatch)
    middleware = HookMiddleware(
        default_registry(),
        execution_id="e1",
        mission_id="hotel_reception",
        harness=harness,
    )
    assert middleware.harness is harness
    assert middleware._base_context().harness is harness
    sub = HookMiddleware.for_subagent(middleware)
    assert sub.harness is harness
    assert sub._base_context().harness is harness

    ctx = HookContext(
        mission_id="hotel_reception",
        mission={"execution": {}},
        tool_name="read_file",
        tool_input={},
        harness=harness,
    )
    decision = deny_builtin_tools(ctx)
    assert decision is not None and decision.action == "deny"
    assert counters.effective_calls == 0
    assert counters.parses == 0


def test_hook_handlers_with_harness_skip_reload(monkeypatch):
    """limit_large_report_write honours context.harness; with
    harness=None it still falls back to the (cached) load, same value."""
    harness = parse_mission_harness_lenient({"output_files": {"required": True}}, source="test")
    big = "x" * 9001
    counters = _counting(monkeypatch)
    ctx = HookContext(
        mission_id="report_mission",
        mission={"execution": {}},
        tool_name="write_file",
        tool_input={"file_path": "output/r.html", "content": big},
        harness=harness,
    )
    decision = limit_large_report_write(ctx)
    assert decision is not None and decision.action == "deny"
    assert counters.effective_calls == 0
    assert counters.parses == 0

    # No harness on the context: helper loads via effective_harness — same value.
    monkeypatch.setattr(
        "runtime.harness.registry.effective_harness",
        lambda *_a, **_k: harness,
    )
    ctx2 = HookContext(
        mission_id="report_mission",
        mission={"execution": {}},
        tool_name="write_file",
        tool_input={"file_path": "output/r.html", "content": big},
    )
    assert limit_large_report_write(ctx2) is not None
