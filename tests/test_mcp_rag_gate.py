"""RAG MCP gate (option b): the rag server must load for missions that
need it even though no mission capability maps to it.

agent_lark_me declares only lark_* capabilities, so the plain
capability ∩ MCP-map gate skipped the rag server entirely — the worker
subagent never got the MCP-served ``search_worker_documents``. Since
PR #21 there is no built-in copy any more: the rag server is the only
source of that tool. The fix unions
``worker_rag`` into the LOAD-ONLY capability list when the mission
declares a worker subagent and/or a documents retrieval
(``effective_mcp_capabilities``); the mission dict and the agent
contexts keep their own capabilities, so the registry permission
check still hides the rag tools from the parent.

No real MCP server: ``aload_mcp_tools`` is faked per server, like
tests/test_mcp_adapter_metadata.py.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.tools import StructuredTool

import runtime.tools  # noqa: F401  (registers the built-in tools)
from app.config import settings
from runtime.tools import mcp_adapter
from runtime.tools.mcp_adapter import (
    effective_mcp_capabilities,
    load_mcp_tools_async,
    mission_uses_mcp_tools,
)
from runtime.tools.registry import registry

LARK_ME_MISSION = {
    "mission_id": "agent_lark_me_mission",
    "capabilities": [
        "lark_messaging",
        "lark_tasks",
        "lark_calendar",
        "lark_sync",
        "lark_base",
    ],
    "execution": {
        "subagents": [{"agent_id": "agent_lark_worker", "name": "lark-worker"}],
        "retrieval": {
            "sources": ["documents"],
            "collection": "lark_worker_documents",
        },
    },
}

RAG_MAP = {
    "rag_hybrid_search": {
        "capability": "documents",
        "read_only": True,
        "requires_approval": False,
    },
    "rag_vector_search": {
        "capability": "documents",
        "read_only": True,
        "requires_approval": False,
    },
    "search_worker_documents": {
        "capability": "worker_rag",
        "read_only": True,
        "requires_approval": False,
    },
}

LARK_MAP = {
    "task_v2_tasklist_list": {
        "capability": "lark_tasks",
        "as": "lark_list_tasklists",
        "read_only": True,
        "requires_approval": False,
    },
}


def _fake_tool(name: str) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda **kwargs: {"ok": True},
        name=name,
        description=f"Fake {name}",
    )


@pytest.fixture()
def _mcp_servers(monkeypatch):
    monkeypatch.setattr(settings, "lark_mcp_server_url", "http://127.0.0.1:9/mcp")
    monkeypatch.setattr(settings, "lark_mcp_tool_capabilities", json.dumps(LARK_MAP))
    monkeypatch.setattr(settings, "rag_mcp_server_url", "http://127.0.0.1:9/rag")
    monkeypatch.setattr(settings, "rag_mcp_tool_capabilities", json.dumps(RAG_MAP))
    monkeypatch.setattr(settings, "hotel_mcp_server_url", "")
    monkeypatch.setattr(settings, "hotel_mcp_tool_capabilities", "")


def _fake_aload(monkeypatch, served: dict[str, list[str]]):
    async def _load(server: str):
        return [_fake_tool(name) for name in served.get(server, [])]

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _load)


# --- effective_mcp_capabilities: the union condition -----------------------


def test_lark_me_mission_unions_worker_rag():
    caps = effective_mcp_capabilities(LARK_ME_MISSION)
    assert caps == [*LARK_ME_MISSION["capabilities"], "worker_rag"]
    # Load-only: the mission itself is untouched.
    assert "worker_rag" not in LARK_ME_MISSION["capabilities"]
    assert "documents" not in LARK_ME_MISSION["capabilities"]


def test_subagents_alone_union_worker_rag():
    mission = {
        "capabilities": ["lark_tasks"],
        "execution": {"subagents": [{"agent_id": "agent_lark_worker"}]},
    }
    assert effective_mcp_capabilities(mission) == ["lark_tasks", "worker_rag"]


def test_documents_retrieval_alone_unions_worker_rag():
    mission = {
        "capabilities": ["lark_tasks"],
        "execution": {"retrieval": {"sources": ["documents"]}},
    }
    assert effective_mcp_capabilities(mission) == ["lark_tasks", "worker_rag"]


def test_retrieval_without_sources_counts_as_documents():
    # A sources-less block falls back to the default sources, which
    # include documents (runtime/hooks/builtin.py).
    mission = {"capabilities": [], "execution": {"retrieval": {"doc_limit": 5}}}
    assert effective_mcp_capabilities(mission) == ["worker_rag"]


def test_retrieval_without_documents_does_not_union():
    mission = {
        "capabilities": ["lark_tasks"],
        "execution": {"retrieval": {"sources": ["faults", "relations"]}},
    }
    assert effective_mcp_capabilities(mission) == ["lark_tasks"]


def test_empty_retrieval_and_no_subagents_does_not_union():
    mission = {"capabilities": ["lark_tasks"], "execution": {"retrieval": {}}}
    assert effective_mcp_capabilities(mission) == ["lark_tasks"]


def test_mission_without_rag_needs_nothing():
    assert effective_mcp_capabilities({"capabilities": ["lark_tasks"], "execution": {}}) == [
        "lark_tasks"
    ]
    assert effective_mcp_capabilities({"capabilities": ["lark_tasks"]}) == ["lark_tasks"]
    assert effective_mcp_capabilities(None) == []


def test_worker_rag_already_declared_is_not_duplicated():
    mission = {
        "capabilities": ["lark_tasks", "worker_rag"],
        "execution": {"subagents": [{"agent_id": "agent_lark_worker"}]},
    }
    assert effective_mcp_capabilities(mission) == ["lark_tasks", "worker_rag"]


# --- async load: both servers, registry visibility -------------------------


async def test_lark_me_loads_both_servers(monkeypatch, _mcp_servers):
    _fake_aload(
        monkeypatch,
        {"lark": ["task_v2_tasklist_list"], "rag": ["search_worker_documents"]},
    )
    registered = await load_mcp_tools_async(effective_mcp_capabilities(LARK_ME_MISSION))
    names = [t.name for t in registered]
    assert "lark_list_tasklists" in names
    assert "search_worker_documents" in names
    # The rag server is the only source of the tool (no built-in
    # since PR #21).
    entry = registry.get("search_worker_documents")
    assert entry is not None and entry.origin == "mcp:rag"
    assert entry.capability == "worker_rag"


async def test_parent_never_sees_rag_tools_but_worker_does(monkeypatch, _mcp_servers):
    _fake_aload(
        monkeypatch,
        {
            "lark": ["task_v2_tasklist_list"],
            "rag": ["rag_hybrid_search", "search_worker_documents"],
        },
    )
    await load_mcp_tools_async(effective_mcp_capabilities(LARK_ME_MISSION))
    parent_ctx = {
        "capabilities": list(LARK_ME_MISSION["capabilities"]),
        "allowed_tools": [],
        "input": {},
    }
    worker_ctx = dict(parent_ctx)
    worker_ctx["capabilities"] = [
        *parent_ctx["capabilities"],
        "web_research",
        "minio",
        "worker_rag",
    ]
    parent_names = {getattr(t, "name", None) for t in registry.get_langchain_tools(parent_ctx)}
    worker_names = {getattr(t, "name", None) for t in registry.get_langchain_tools(worker_ctx)}
    # Load-only union: the parent gains no rag capability.
    assert "search_worker_documents" not in parent_names
    assert "rag_hybrid_search" not in parent_names
    # The worker gets the MCP-served search tool through its own
    # extra capability — and no documents tool (it was never granted
    # "documents" either).
    assert "search_worker_documents" in worker_names
    assert "rag_hybrid_search" not in worker_names


async def test_mission_without_rag_does_not_load_rag_server(monkeypatch, _mcp_servers):
    _fake_aload(
        monkeypatch,
        {"lark": ["task_v2_tasklist_list"], "rag": ["search_worker_documents"]},
    )
    mission = {"capabilities": ["lark_tasks"], "execution": {}}
    caps = effective_mcp_capabilities(mission)
    assert mission_uses_mcp_tools(caps) is True  # lark side still gates on
    registered = await load_mcp_tools_async(caps)
    assert [t.name for t in registered] == ["lark_list_tasklists"]
    # The rag server was not loaded, and there is no built-in copy
    # (PR #21), so the tool is absent rather than silently Qdrant-backed.
    assert registry.get("search_worker_documents") is None


async def test_gate_skips_load_when_no_mcp_capability_at_all(monkeypatch, _mcp_servers):
    called: list[str] = []

    async def _load(server: str):
        called.append(server)
        return []

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _load)
    mission = {"capabilities": ["unrelated_cap"], "execution": {}}
    caps = effective_mcp_capabilities(mission)
    assert mission_uses_mcp_tools(caps) is False
    assert called == []


async def test_rag_load_failure_leaves_lark_tools_and_warns(monkeypatch, _mcp_servers, caplog):
    async def _load(server: str):
        if server == "rag":
            raise ConnectionError("rag server down")
        return [_fake_tool("task_v2_tasklist_list")]

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _load)
    registered = await load_mcp_tools_async(effective_mcp_capabilities(LARK_ME_MISSION))
    assert [t.name for t in registered] == ["lark_list_tasklists"]
    # No built-in fallback (PR #21): a failed rag load leaves the tool
    # absent, and the failure is logged, not swallowed.
    assert registry.get("search_worker_documents") is None
    assert "Could not load MCP tools from http://127.0.0.1:9/rag" in caplog.text
