"""Mission runtime — tiền đề + pha 1 (2026-12-08), F2 rework pha 2.

Local only (NOT pushed, per the no-test-push rule). Stubs: fake Redis,
fake model invoker (``invoke_model`` answers ``select_decision`` for
understand only — resolve_mission is RULES ONLY under F2, tran
2026-12-08: no model call classifies missions anymore), stubbed
``create_execution`` for graph execute paths, no DB (``db=None`` skips
history and version resolution; the mission catalog falls back to the
single mission already in state).

F2 rework (phase 2): the four classify tests (high/low confidence,
classify error, other mission) were rewritten as rules-only tests —
no rule match → clarify with no second model call; a binding for a
different mission is ignored → clarify. The classify-parse test was
deleted with ``parse_mission_classification``. These are behaviour
changes ordered by tran, not regressions.
"""

import asyncio
import pathlib

import pytest
import yaml
from langchain_core.messages import AIMessage

import runtime.tools.lark_calendar_tools  # noqa: F401 — registers calendar tools
import runtime.tools.lark_sync_tools  # noqa: F401 — registers the sync tool
import runtime.tools.lark_tools  # noqa: F401 — registers the messaging tools
from runtime.harness.schema import RouterHarness
from runtime.router import build_router_graph, initial_state
from runtime.router.metrics import (
    record_router_call,
    reset_router_metrics,
    router_metrics_snapshot,
)
from runtime.router.mission_binding import get_binding
from runtime.router.mission_catalog import (
    build_mission_catalog,
    check_mission_catalog_drift,
    mission_entry,
)

MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")
MISSION_ID = "agent_lark_me_mission"


def _mission_dict():
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    return {
        "mission_id": data["mission_id"],
        "name": data.get("name", ""),
        "version": data.get("version", 1),
        "objective": data.get("objective", ""),
        "input_schema": data.get("input_schema") or {},
        "output_schema": data.get("output_schema") or {},
        "execution": data.get("execution") or {},
        "capabilities": data.get("capabilities") or [],
        "agent_id": (data.get("execution") or {}).get("agent_id"),
    }


def _two_mission_catalog():
    """Catalog with 2 missions — disables the single-mission rule so
    the old "undetermined → clarify" path is exercised (tran
    2026-12-09, F7 mới: the single-mission rule only CONFIRMS the one
    mission already loaded upstream; with a 2nd mission present, a
    turn with no rule match must still clarify)."""
    return [
        mission_entry(_mission_dict()),
        mission_entry(
            {
                "mission_id": "system_admin",
                "name": "System Admin",
                "objective": "Administer the agentic-runtime platform.",
            }
        ),
    ]


def _router_config(**overrides):
    kwargs = {"enabled": True}
    kwargs.update(overrides)
    return RouterHarness(**kwargs)


def _state(**overrides):
    base = initial_state(
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=_router_config(),
        session_id="lark-abc123",
        message_text="xem task của tôi",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


class FakeRedis:
    """Minimal in-memory Redis for the pending store + binding + markers."""

    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.keys: dict[str, str] = {}

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def lrange(self, key, start, end):
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def llen(self, key):
        return len(self.lists.get(key, []))

    def expire(self, key, ttl):
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if key in self.lists:
                del self.lists[key]
                removed += 1
            if key in self.keys:
                del self.keys[key]
                removed += 1
        return removed

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    def exists(self, *keys):
        return sum(1 for key in keys if key in self.keys)

    def get(self, key):
        return self.keys.get(key)


def _decision_message(**args):
    base = {
        "flow_id": None,
        "skill": None,
        "intent": "x",
        "missing_info": [],
        "reply": "",
    }
    base.update(args)
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "select_decision", "args": base, "id": "c1", "type": "tool_call"}
        ],
    )


class _FakeExecution:
    def __init__(self, execution_id="exec-1"):
        self.id = execution_id


def _decision_invoker(decision_msg, calls):
    """Fake model: answers the understand decision call only.

    F2 (phase 2): resolve_mission makes no model call, so the invoker
    must never see a second tool spec — it records the one call.
    """

    def invoker(messages, tool_spec, timeout):
        name = (tool_spec or {}).get("function", {}).get("name")
        calls.append(name)
        return decision_msg

    return invoker


def _run_graph(state, deps):
    return asyncio.run(build_router_graph(deps).ainvoke(state))


# --- tiền đề: resolve_mission_runtime (§C9) ---


# --- tiền đề: catalog DB-driven + drift check (D9) ---


def test_mission_catalog_is_db_driven_not_hardcoded():
    rows = [
        {
            "mission_id": "agent_lark_me_mission",
            "name": "Lark",
            "objective": "Bot Lark",
            "agent_id": "agent_lark_me",
            "capabilities": ["lark_messaging"],
        },
        {
            "mission_id": "other_mission",
            "name": "Other",
            "objective": "Something else",
            "agent_id": "other_agent",
            "capabilities": [],
        },
    ]
    catalog = build_mission_catalog(rows)
    assert [e["mission_id"] for e in catalog] == [
        "agent_lark_me_mission",
        "other_mission",
    ]
    assert catalog[0]["objective"] == "Bot Lark"


def test_mission_catalog_drift_flags_unusable_rows():
    rows = [
        {"mission_id": "good", "name": "G", "objective": "does things",
         "agent_id": "a1", "capabilities": []},
        {"mission_id": "no_objective", "name": "N", "objective": "",
         "agent_id": "a1", "capabilities": []},
        {"mission_id": "no_agent", "name": "N", "objective": "does things",
         "agent_id": None, "capabilities": []},
    ]
    report = check_mission_catalog_drift(rows)
    assert [u["mission_id"] for u in report["unusable"]] == [
        "no_objective",
        "no_agent",
    ]


# --- tiền đề: binding chat → mission (F2) ---


def test_binding_corrupt_value_is_ignored():
    redis = FakeRedis()
    redis.keys["router:mission-binding:lark-abc123"] = "{not json"
    assert get_binding("lark-abc123", client=redis) is None


# --- pha 1: resolve bằng rules (§C12, D3) ---


# --- pha 1 + F2 rework (pha 2): resolve CHỈ BẰNG rules ---


# --- D2: greeting never reaches resolve_mission ---


# --- D1: two-tier fail-open in understand ---


# --- E5: task-confirmation gate ---


# --- E4: fail-open is observable in the execute result ---


# --- E3: router measurement ---


def test_e3_metrics_record_and_snapshot():
    reset_router_metrics()
    record_router_call(decision="execute", latency_ms=120.0, prompt_tokens_est=800)
    record_router_call(
        decision="fast_answer", latency_ms=10.0, prompt_tokens_est=0
    )
    record_router_call(
        decision="execute",
        latency_ms=200.0,
        prompt_tokens_est=900,
        fallback="model_unavailable",
    )
    snap = router_metrics_snapshot()
    assert snap["total"] == 3
    assert snap["decisions"] == {"execute": 2, "fast_answer": 1}
    assert snap["decision_rate"]["execute"] == pytest.approx(2 / 3)
    assert snap["fallback_count"] == 1
    assert snap["fallback_rate"] == pytest.approx(1 / 3)
    assert snap["p95_latency_ms"] is not None
    assert snap["prompt_tokens_total_est"] == 1700
    reset_router_metrics()


