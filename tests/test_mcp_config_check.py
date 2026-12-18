"""Startup config-drift check (runtime/tools/mcp_config_check.py).

Uses the real seeds (seeds/missions), real skill maps (skills/) and the
real .env.example map — no LLM, no MCP server, no network. The only
inputs the tests change are the capability-map settings and the two
check flags.
"""

from __future__ import annotations

import json
import logging
import pathlib

import pytest

from app.config import settings
from runtime.tools import mcp_config_check as check
from runtime.tools.mcp_config_check import (
    ConfigDriftError,
    DriftReport,
    collect_drift,
    run_startup_config_check,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGGER = "runtime.tools.mcp_config_check"


def _example_map(key: str = "LARK_MCP_TOOL_CAPABILITIES") -> dict:
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            return json.loads(line.split("=", 1)[1])
    raise AssertionError(f"{key} not in .env.example")


def _example_value(key: str) -> str:
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1]
    raise AssertionError(f"{key} not in .env.example")


def _without_capability(mapping: dict, capability: str) -> dict:
    return {k: v for k, v in mapping.items() if v["capability"] != capability}


def _example_names_for(capability: str) -> set[str]:
    return {
        v.get("as") or k
        for k, v in _example_map().items()
        if v["capability"] == capability
    }


@pytest.fixture
def lark_map(monkeypatch):
    def _set(mapping: dict | str) -> None:
        raw = mapping if isinstance(mapping, str) else json.dumps(mapping)
        monkeypatch.setattr(settings, "lark_mcp_tool_capabilities", raw)

    monkeypatch.setattr(settings, "hotel_mcp_tool_capabilities", "")
    # Reference config for the RAG server too (.env.example carries
    # RAG_MCP_SERVER_URL + RAG_MCP_TOOL_CAPABILITIES): without it the
    # lark_me mission — worker subagent + documents retrieval — would
    # always report rag_not_loaded, and "example covers everything"
    # could never be ok.
    monkeypatch.setattr(
        settings, "rag_mcp_server_url", _example_value("RAG_MCP_SERVER_URL")
    )
    monkeypatch.setattr(
        settings,
        "rag_mcp_tool_capabilities",
        _example_value("RAG_MCP_TOOL_CAPABILITIES"),
    )
    # Reference config for the AWING Base server too (.env.example
    # carries AWING_BASE_MCP_SERVER_URL + AWING_BASE_MCP_TOOL_CAPABILITIES):
    # without it agent_manager_crm_mission's crm_read / crm_write would
    # always report as unbacked capabilities.
    monkeypatch.setattr(
        settings,
        "awing_base_mcp_server_url",
        _example_value("AWING_BASE_MCP_SERVER_URL"),
    )
    monkeypatch.setattr(
        settings,
        "awing_base_mcp_tool_capabilities",
        _example_value("AWING_BASE_MCP_TOOL_CAPABILITIES"),
    )
    monkeypatch.setattr(settings, "config_drift_check", True)
    monkeypatch.setattr(settings, "config_drift_strict", False)
    return _set


def test_env_example_map_covers_every_seeded_skill_tool(lark_map):
    """.env.example is the reference config: it must serve every tool the
    seeded skills name and every capability the seeded missions declare."""
    lark_map(_example_map())
    report = check.check_config_drift()
    assert report.ok, report.format()


def test_map_without_base_entries_reports_base_tools_and_capability(lark_map):
    """The live drift seen 2026-12-07: .env had the 5 task/IM entries
    but not the 2 bitable ones that .env.example has."""
    lark_map(_without_capability(_example_map(), "lark_base"))
    report = check.check_config_drift()
    base_tools = _example_names_for("lark_base")
    assert base_tools  # the example map does carry Base tools
    assert set(report.missing_tools) == base_tools
    for tool in base_tools:
        assert report.missing_tools[tool] == [
            "agent_lark_me_mission/agent-lark node base-query"
        ]
    assert report.unbacked_capabilities == {"agent_lark_me_mission": ["lark_base"]}
    assert report.ungranted_tools == {}
    assert report.unknown_skills == {}
    assert "LARK_MCP_TOOL_CAPABILITIES" in report.format()


def test_empty_map_reports_every_mcp_only_capability(lark_map):
    lark_map("")
    report = check.check_config_drift()
    # Every example-mapped tool a seeded skill uses goes missing ...
    example_names = {v.get("as") or k for k, v in _example_map().items()}
    assert set(report.missing_tools) <= example_names
    assert _example_names_for("lark_base") <= set(report.missing_tools)
    assert _example_names_for("lark_tasks") & set(report.missing_tools)
    # ... and the capabilities only MCP backs lose their tools; lark_messaging
    # still has built-in tools, so it stays backed.
    assert report.unbacked_capabilities == {
        "agent_lark_me_mission": ["lark_base", "lark_tasks"]
    }


def test_rename_and_served_name_both_count_as_available(lark_map):
    mapping = _example_map()
    # Drop "as" from one Base entry: the tool then registers under its
    # served name, which the skill does not use -> that one tool is missing.
    served, entry = next((k, v) for k, v in mapping.items() if v["capability"] == "lark_base")
    renamed = entry.pop("as")
    lark_map(mapping)
    report = check.check_config_drift()
    assert set(report.missing_tools) == {renamed}
    assert report.unbacked_capabilities == {}  # lark_base still has a tool


def test_mapped_tool_with_ungranted_capability_is_reported(lark_map):
    mapping = _example_map()
    served, entry = next((k, v) for k, v in mapping.items() if v["capability"] == "lark_base")
    entry["capability"] = "not_a_mission_capability"
    lark_map(mapping)
    report = check.check_config_drift()
    name = entry["as"]
    assert report.ungranted_tools[name][0] == "not_a_mission_capability"
    assert report.ungranted_tools[name][1] == [
        "agent_lark_me_mission/agent-lark node base-query"
    ]
    assert name not in report.missing_tools


def test_collect_drift_unknown_skill_and_builtin_names():
    from runtime.builtin_tools import BUILTIN_TOOL_NAMES
    from runtime.skills.map_plan import MapNode, SkillMap

    builtin = sorted(BUILTIN_TOOL_NAMES)[0]

    class _Skill:
        name = "s1"
        map = SkillMap(
            skill_name="s1", start="n1",
            nodes=[MapNode(id="n1", tools=[builtin, "t_ok", "t_missing"])],
            reply_tools=["t_reply"],
        )

    missions = [{
        "mission_id": "m1",
        "capabilities": ["c1", "c_none"],
        "execution": {"skills": ["s1", "s_absent"]},
    }]
    report = collect_drift(missions, {"s1": _Skill()}, {"t_ok": "c1", "t_reply": "c2"}, ["X_MAP"])
    assert report.missing_tools == {"t_missing": ["m1/s1 node n1"]}
    assert report.ungranted_tools == {"t_reply": ("c2", ["m1/s1 reply_tools"])}
    assert report.unbacked_capabilities == {"m1": ["c_none"]}
    assert report.unknown_skills == {"m1": ["s_absent"]}
    assert not report.ok


def test_guest_output_capability_counts_as_mission_capability():
    missions = [{
        "mission_id": "m1",
        "capabilities": [],
        "harness": {"guest_output": {"register_reply_tools": True, "capability": "guest_cap"}},
    }]
    report = collect_drift(missions, {}, {}, [])
    assert report.unbacked_capabilities == {"m1": ["guest_cap"]}


def test_startup_logs_exactly_one_warning_on_drift(lark_map, caplog):
    lark_map(_without_capability(_example_map(), "lark_base"))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        report = run_startup_config_check("api")
    assert report is not None and not report.ok
    warnings = [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert msg.startswith("[api] Config drift:")
    for tool in _example_names_for("lark_base"):
        assert tool in msg
    assert "lark_base" in msg and "base-query" in msg


def test_startup_no_drift_logs_info_only(lark_map, caplog):
    lark_map(_example_map())
    with caplog.at_level(logging.INFO, logger=LOGGER):
        report = run_startup_config_check("worker")
    assert report is not None and report.ok
    assert not [r for r in caplog.records if r.name == LOGGER and r.levelno >= logging.WARNING]
    assert any(r.name == LOGGER and r.levelno == logging.INFO for r in caplog.records)


def test_strict_mode_raises_on_drift(lark_map, monkeypatch):
    lark_map(_without_capability(_example_map(), "lark_base"))
    monkeypatch.setattr(settings, "config_drift_strict", True)
    with pytest.raises(ConfigDriftError, match="lark_list_base_tables|lark_search_base_records"):
        run_startup_config_check("api")


def test_strict_mode_passes_when_config_matches(lark_map, monkeypatch):
    lark_map(_example_map())
    monkeypatch.setattr(settings, "config_drift_strict", True)
    assert run_startup_config_check("api").ok


def test_disabled_check_does_nothing(lark_map, monkeypatch, caplog):
    lark_map("")
    monkeypatch.setattr(settings, "config_drift_check", False)
    monkeypatch.setattr(check, "check_config_drift", lambda: pytest.fail("must not run"))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert run_startup_config_check("api") is None
    assert not [r for r in caplog.records if r.name == LOGGER]


def test_check_failure_never_breaks_startup(lark_map, monkeypatch, caplog):
    monkeypatch.setattr(settings, "config_drift_strict", True)

    def _boom():
        raise OSError("seeds unreadable")

    monkeypatch.setattr(check, "check_config_drift", _boom)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert run_startup_config_check("worker") is None
    assert "Config drift check skipped (worker): seeds unreadable" in caplog.text


def test_drift_report_ok_when_empty():
    assert DriftReport().ok


def test_rag_reference_config_has_no_rag_drift(lark_map):
    """The .env.example RAG map + URL serve the lark_me mission's
    worker/retrieval need, so the RAG bucket stays empty."""
    lark_map(_example_map())
    report = check.check_config_drift()
    assert report.rag_not_loaded == {}
    assert report.ok, report.format()


def test_rag_not_loaded_when_server_url_empty(lark_map, monkeypatch):
    lark_map(_example_map())
    monkeypatch.setattr(settings, "rag_mcp_server_url", "")
    report = check.check_config_drift()
    assert report.rag_not_loaded == {
        "agent_lark_me_mission": [
            "RAG_MCP_SERVER_URL is empty (rag server not configured)"
        ]
    }
    assert not report.ok
    assert "RAG MCP" in report.format()
    assert "RAG_MCP_SERVER_URL" in report.format()


def test_rag_not_loaded_when_worker_rag_unmapped(lark_map, monkeypatch):
    lark_map(_example_map())
    rag_map = _example_map("RAG_MCP_TOOL_CAPABILITIES")
    rag_map = {k: v for k, v in rag_map.items() if v["capability"] != "worker_rag"}
    monkeypatch.setattr(
        settings, "rag_mcp_tool_capabilities", json.dumps(rag_map)
    )
    report = check.check_config_drift()
    assert report.rag_not_loaded == {
        "agent_lark_me_mission": [
            "worker_rag is not mapped in RAG_MCP_TOOL_CAPABILITIES "
            "(search_worker_documents will not register from the rag server)"
        ]
    }
    assert not report.ok


def test_collect_drift_rag_bucket_unit():
    needs_rag = {
        "mission_id": "m1",
        "capabilities": ["c1"],
        "execution": {"subagents": [{"agent_id": "agent_lark_worker"}]},
    }
    no_rag = {"mission_id": "m2", "capabilities": ["c1"], "execution": {}}
    empty_url = {"server_url": "", "worker_rag_mapped": True}
    report = collect_drift([needs_rag, no_rag], {}, {"t": "c1"}, [], empty_url)
    assert report.rag_not_loaded == {
        "m1": ["RAG_MCP_SERVER_URL is empty (rag server not configured)"]
    }
    # No rag_config -> the RAG check is skipped (old callers unaffected).
    assert collect_drift([needs_rag], {}, {}, []).rag_not_loaded == {}
    # Configured + mapped -> no bucket.
    configured = {"server_url": "http://localhost:8002/mcp", "worker_rag_mapped": True}
    assert collect_drift([needs_rag], {}, {}, [], configured).rag_not_loaded == {}


def test_api_lifespan_runs_the_check(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app

    calls: list[str] = []
    monkeypatch.setattr(check, "run_startup_config_check", lambda c: calls.append(c))
    with TestClient(create_app()):
        pass
    assert calls == ["api"]


def test_worker_init_signal_runs_the_check_and_strict_exits(monkeypatch):
    from celery.signals import worker_init

    import app.worker.celery_app  # noqa: F401  (connects the receiver)

    calls: list[str] = []
    monkeypatch.setattr(check, "run_startup_config_check", lambda c: calls.append(c))
    worker_init.send(sender=None)
    assert calls == ["worker"]

    def _strict(component):
        raise ConfigDriftError("drift")

    monkeypatch.setattr(check, "run_startup_config_check", _strict)
    # Celery's dispatch swallows Exception; the strict path must exit.
    with pytest.raises(SystemExit) as exc:
        worker_init.send(sender=None)
    assert exc.value.code == 1
