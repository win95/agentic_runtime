"""Layer enforcement tests — L2 call-time gate, L3 validate_results FAIL
(tran 2026-11-13).

Principle under test: reads stay open so the agent can build context;
what is enforced is the *data* scope (asset) and the *effect* layer
(call-time hook).
"""

from __future__ import annotations

import asyncio

import runtime.tools  # noqa: F401 — importing registers the built-in tools
from runtime.hooks import builtin
from runtime.hooks.events import HookContext
from runtime.mission_graph import validate_results
from runtime.scope import scope_violations_in_evidence

# --- L2: enforce_layer hook ----------------------------------------------

def _hook_ctx(tool_name, tool_input=None, **overrides):
    ctx = HookContext(
        execution_id="e1",
        mission_id="system_admin",
        tool_name=tool_name,
        tool_input=tool_input or {},
        capabilities=["system_admin"],
        allowed_tools=["get_missions"],
    )
    for key, value in overrides.items():
        setattr(ctx, key, value)
    return ctx


def test_enforce_layer_denies_unknown_tool():
    decision = builtin.enforce_layer(_hook_ctx("not_a_tool"))
    assert decision is not None and decision.action == "deny"


def test_enforce_layer_denies_capability_mismatch():
    decision = builtin.enforce_layer(
        _hook_ctx("search_fault_history", capabilities=["system_admin"])
    )
    assert decision is not None and decision.action == "deny"


def test_enforce_layer_denies_write_outside_allowed_tools():
    decision = builtin.enforce_layer(_hook_ctx("save_mission", {"mission_id": "x"}))
    assert decision is not None and decision.action == "deny"


def test_enforce_layer_allows_read_outside_allowed_tools():
    assert builtin.enforce_layer(_hook_ctx("get_missions")) is None
    assert builtin.enforce_layer(
        _hook_ctx("get_executions", capabilities=["system_admin"])
    ) is None


def test_enforce_layer_allows_write_in_allowed_tools():
    assert builtin.enforce_layer(
        _hook_ctx("get_missions", capabilities=["system_admin"],
                  allowed_tools=["get_missions"])
    ) is None


def test_enforce_layer_skips_builtin_tools():
    assert builtin.enforce_layer(_hook_ctx("read_file", {"path": "/x"})) is None


# --- L3: validate_results FAILs on out-of-scope evidence -----------------

def _valid_state(**overrides):
    evidence = overrides.pop("evidence", [])
    state = {
        "mission": {
            "output_schema": {"properties": {
                "answer": {}, "actions_taken": {}, "evidence": {},
            }},
        },
        "evidence": evidence,
        "result": {
            "answer": "done",
            "actions_taken": [],
            "evidence": evidence,
        },
        "errors": [],
        "input": {},
    }
    state.update(overrides)
    return state


def test_validate_fails_evidence_outside_asset_scope():
    evidence = [{
        "source": "fault_history", "summary": "fault on O99",
        "data": {"asset_id": "O99", "id": "fh-1"},
    }]
    out = asyncio.run(validate_results(_valid_state(
        evidence=evidence, input={"asset_id": "O21"},
    )))
    assert out["status"] == "FAILED"
    assert any("outside execution scope" in e for e in out["errors"])


def test_validate_passes_in_scope_evidence():
    evidence = [{
        "source": "fault_history", "summary": "fault on O21",
        "data": {"asset_id": "O21", "id": "fh-1"},
    }]
    out = asyncio.run(validate_results(_valid_state(
        evidence=evidence, input={"asset_id": "O21"},
    )))
    assert out["status"] == "SUCCEEDED"


def test_scope_violations_pure_helpers():
    assert scope_violations_in_evidence(
        [{"source": "x", "data": {"asset_id": "O21"}}], asset_id="O21"
    ) == []
    assert len(scope_violations_in_evidence(
        [{"source": "x", "data": {"asset_id": "O99"}}], asset_id="O21"
    )) == 1
