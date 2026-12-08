"""Worker subagent (agent_lark_worker, B3) wiring tests.

Pins the worker plumbing, not the worker's LLM behaviour:
  - the worker's session sandbox backend is resolved with the same
    session_id + agent_id=agent_lark_worker (the parent stays
    sandbox:false — lark_me never gets a backend of its own);
  - the worker is compiled as a CompiledSubAgent that keeps its own
    backend (the parent's build_deep_agent gets backend=None);
  - the worker gets the worker-only tools (tavily + minio) and no
    Lark write tools; the parent gets neither;
  - minio_upload_file uploads via the bound backend and returns the
    object key + presigned URL; the unbound tool errors clearly;
  - the worker backend's files merge into result["files"];
  - a dead sandbox / missing worker version never breaks the run.

No LLM, no server, no MinIO: the Deep Agent is faked (same pattern
as test_sandbox_wiring._fake_deep_agent), the sandbox resolver and
the version lookup are patched, and MinIO is a stub. The RAG test
lives at the end of this file (added with the Step 5b code).
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import runtime.tools  # noqa: F401  — registers tavily + minio + lark tools
from runtime import deep_agent as deep_agent_module
from runtime.deep_agent import WORKER_RESPONSE_FORMAT
from runtime.mission_graph import run_mission
from runtime.tools.registry import registry

WORKER_AGENT_ID = "agent_lark_worker"

# A lark_me-shaped mission, minus the skill map (harness flow disabled
# pins the free-form path — same reason as test_sandbox_wiring: the
# fake agent cannot drive a router). The worker declaration is what
# these tests exercise; the caller agent is a generic one so the
# tests do not need a LarkAgent.
WORKER_MISSION = {
    "mission_id": "worker_caller_mission",
    "name": "Worker Caller",
    "version": 1,
    "objective": "Answer the user, delegating file work to the worker.",
    "input_schema": {"type": "object", "required": ["message"]},
    "output_schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "actions_taken": {"type": "array"},
            "files": {"type": "array"},
        },
    },
    "execution": {
        "mode": "autonomous",
        "agent_id": "fault_investigator",
        "sandbox": False,
        "subagents": [
            {"agent_id": WORKER_AGENT_ID, "name": "lark-worker", "sandbox": True}
        ],
        "harness": {"flow_subgraph": {"enabled": False}},
    },
    "capabilities": [],
    "agent_id": "fault_investigator",
}

INPUT = {"message": "gửi tôi file CSV thống kê"}


class _WorkerBackend:
    """OpenSandboxBackend stand-in (files-API export + download)."""

    def __init__(self, *, backend_id="sbx-worker-1", items=None):
        self.id = backend_id
        self._items = items or []
        self.begin_calls: list[float] = []
        self.download_calls: list[list[str]] = []

    def begin_run_export(self, started_at):
        self.begin_calls.append(started_at)

    def list_output_files_for_export(self, run_started_at, clock_skew=0.0):
        return list(self._items), []

    def download_files(self, paths):
        self.download_calls.append(list(paths))
        return [
            SimpleNamespace(path=p, content=b"<html>report</html>", error=None)
            for p in paths
        ]


def _fake_worker_version():
    return SimpleNamespace(
        model="@cf/google/gemma-4-26b-a4b-it",
        temperature=0.0,
        allowed_tools=["tavily_search", "tavily_extract", "minio_upload_file"],
        prompt_text="You are the worker.",
        version=1,
        manifest_sha256="deadbeef",
    )


def _install_fake_agent(monkeypatch, calls):
    """Stand-in Deep Agent returning a canned outcome (no LLM).

    Captures every build_deep_agent call as (kwargs, return) so the
    worker call (response_format set) can be told apart from the
    parent call (response_format None).
    """
    outcome = {
        "summary": "Đã gửi file thống kê.",
        "evidence": [
            {
                "source": "deep_agent",
                "kind": "worker",
                "summary": "Worker produced the statistics file.",
                "stub": False,
            }
        ],
        "actions_taken": [],
        "errors": [],
    }

    def fake_build(*args, **kwargs):
        agent = object()
        calls.append((dict(kwargs), agent))
        return agent

    def fake_run(agent, mission_arg, input_data, **kwargs):
        return dict(outcome)

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)


def _install_fake_version(monkeypatch, worker_version):
    import runtime.mission_graph as mission_graph

    def fake_resolve(agent_id):
        if agent_id == WORKER_AGENT_ID:
            return worker_version, False, False
        return None, False, False

    async def fake_resolve_async(agent_id):
        # Phase D (local-only): the node resolves versions via the
        # async twin now.
        return fake_resolve(agent_id)

    monkeypatch.setattr(mission_graph, "_resolve_agent_version", fake_resolve)
    monkeypatch.setattr(mission_graph, "_resolve_agent_version_async", fake_resolve_async)


def _install_fake_resolver(monkeypatch, calls, backend_or_error):
    import app.services.sandbox_service as sandbox_service

    def fake_resolve(db, *, session_id, agent_id, mission_id, **kwargs):
        calls.append((session_id, agent_id))
        if isinstance(backend_or_error, Exception):
            raise backend_or_error
        return backend_or_error

    async def fake_resolve_async(db, *, session_id, agent_id, mission_id, **kwargs):
        # Phase D (local-only): the node resolves sandboxes via the
        # async twin now.
        return fake_resolve(db, session_id=session_id, agent_id=agent_id,
                            mission_id=mission_id, **kwargs)

    monkeypatch.setattr(
        sandbox_service, "resolve_session_sandbox", fake_resolve
    )
    monkeypatch.setattr(
        sandbox_service, "resolve_session_sandbox_async", fake_resolve_async
    )


def _worker_call(calls):
    """The build_deep_agent call for the worker (response_format set)."""
    for kwargs, agent in calls:
        if kwargs.get("response_format") is not None:
            return kwargs, agent
    raise AssertionError("no worker build_deep_agent call captured")


def _parent_call(calls):
    for kwargs, agent in calls:
        if kwargs.get("response_format") is None:
            return kwargs, agent
    raise AssertionError("no parent build_deep_agent call captured")


def test_worker_backend_resolved_same_session(monkeypatch):
    calls: list = []
    resolver_calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    backend = _WorkerBackend()
    _install_fake_resolver(monkeypatch, resolver_calls, backend)
    final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w1", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    # One resolve, for the worker only (the parent is sandbox:false).
    assert resolver_calls == [("sess-1", WORKER_AGENT_ID)]
    assert any("Worker 'lark-worker' ready" in n for n in final.get("notes") or [])


def test_worker_compiled_subagent_keeps_own_backend(monkeypatch):
    calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    backend = _WorkerBackend()
    _install_fake_resolver(monkeypatch, [], backend)
    final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w2", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    worker_kwargs, worker_agent = _worker_call(calls)
    parent_kwargs, _parent_agent = _parent_call(calls)
    # The worker keeps its own backend; the parent has none.
    assert worker_kwargs["backend"] is backend
    assert parent_kwargs["backend"] is None
    # The worker is compiled with the structured response format and
    # no skills (its behaviour is fully in its version prompt).
    assert worker_kwargs["response_format"] == WORKER_RESPONSE_FORMAT
    assert worker_kwargs["skills"] is None
    # The parent receives the worker as an extra subagent, carrying
    # the compiled runnable the worker call returned.
    extras = parent_kwargs.get("extra_subagents") or []
    assert len(extras) == 1
    assert extras[0]["name"] == "lark-worker"
    assert extras[0]["runnable"] is worker_agent
    # The worker's middleware is subagent-mode (shared counters with
    # the parent), not a fresh parent middleware.
    (worker_mw,) = worker_kwargs["middleware"]
    assert getattr(worker_mw, "subagent_mode", False) is True


async def test_worker_only_tavily_and_minio(monkeypatch):
    # search_worker_documents is served only by the rag MCP server
    # since PR #21 (no built-in copy): register it the way a run does —
    # load_mcp_tools_async with the server faked (no network), as in
    # tests/test_mcp_rag_gate.py. The registry is restored after the
    # test by the conftest isolation fixture.
    import json

    from langchain_core.tools import StructuredTool

    from app.config import settings
    from runtime.tools import mcp_adapter

    monkeypatch.setattr(settings, "lark_mcp_server_url", "")
    monkeypatch.setattr(settings, "hotel_mcp_server_url", "")
    monkeypatch.setattr(settings, "rag_mcp_server_url", "http://127.0.0.1:9/rag")
    monkeypatch.setattr(
        settings,
        "rag_mcp_tool_capabilities",
        json.dumps({"search_worker_documents": {
            "capability": "worker_rag", "read_only": True, "requires_approval": False,
        }}),
    )

    async def _fake_aload(server: str):
        if server != "rag":
            return []
        return [StructuredTool.from_function(
            func=lambda **kwargs: {"ok": True},
            name="search_worker_documents",
            description="Fake rag search_worker_documents",
        )]

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _fake_aload)
    await mcp_adapter.load_mcp_tools_async(["worker_rag"])
    assert registry.get("search_worker_documents").origin == "mcp:rag"

    parent_ctx = {
        "capabilities": [
            "lark_messaging",
            "lark_tasks",
            "lark_calendar",
            "lark_sync",
            "lark_base",
        ],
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
    worker_ctx["allowed_tools"] = [
        "tavily_search",
        "tavily_extract",
        "minio_upload_file",
    ]
    parent_names = {
        getattr(t, "name", None)
        for t in registry.get_langchain_tools(parent_ctx)
    }
    worker_names = {
        getattr(t, "name", None)
        for t in registry.get_langchain_tools(worker_ctx)
    }
    # Worker-only tools do not leak to the parent.
    assert "tavily_search" not in parent_names
    assert "minio_upload_file" not in parent_names
    assert "search_worker_documents" not in parent_names
    # The worker gets them…
    assert "tavily_search" in worker_names
    assert "tavily_extract" in worker_names
    assert "minio_upload_file" in worker_names
    assert "search_worker_documents" in worker_names
    # …and no Lark write tools (they are not in its allowed_tools).
    assert "lark_reply_message" not in worker_names
    assert "lark_send_message" not in worker_names
    assert "lark_send_card" not in worker_names


def test_worker_response_format_shape():
    props = WORKER_RESPONSE_FORMAT["properties"]
    assert set(WORKER_RESPONSE_FORMAT["required"]) == {"files", "summary"}
    file_props = props["files"]["items"]["properties"]
    assert "minio_key" in file_props
    assert "filename" in file_props
    assert set(props["files"]["items"]["required"]) == {"minio_key", "filename"}


def test_minio_upload_file_bound_and_unbound(monkeypatch):
    from infra import minio_client
    from runtime.tools.minio_tools import bind_minio_upload_backend, minio_upload_file

    uploaded: dict = {}
    monkeypatch.setattr(
        minio_client,
        "upload_bytes",
        lambda key, data, content_type: uploaded.update(
            key=key, data=data, content_type=content_type
        ),
    )
    monkeypatch.setattr(
        minio_client,
        "presigned_get_url",
        lambda key: f"https://minio.example/{key}",
    )
    # Unbound: a structured error, never a raise.
    result = minio_upload_file.invoke({"path": "output/report.html"})
    assert "error" in result and "no sandbox backend bound" in result["error"]

    backend = _WorkerBackend()
    bound = bind_minio_upload_backend(
        minio_upload_file,
        backend,
        agent_id=WORKER_AGENT_ID,
        session_id="sess-1",
        execution_id="exec_w3",
    )
    result = bound.invoke({"path": "output/report.html"})
    assert "error" not in result, result
    assert result["object_key"] == (
        "artifacts/agents/agent_lark_worker/sessions/sess-1/"
        "executions/exec_w3/report.html"
    )
    assert result["filename"] == "report.html"
    assert result["size"] == len(b"<html>report</html>")
    assert result["url"] == f"https://minio.example/{result['object_key']}"
    assert uploaded["key"] == result["object_key"]
    assert uploaded["data"] == b"<html>report</html>"
    # The registered tool itself is never mutated (model_copy).
    assert "error" in minio_upload_file.invoke({"path": "output/report.html"})
    # Unsafe paths are rejected.
    assert "error" in bound.invoke({"path": "../etc/passwd"})
    assert "error" in bound.invoke({"path": "/etc/passwd"})
    assert "error" in bound.invoke({"path": "  "})


def test_worker_export_merges_files_into_result(monkeypatch):
    calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    backend = _WorkerBackend(
        items=[
            {
                "path": "/output/report.html",
                "size": 8,
                "modified_at": datetime(2030, 1, 1, tzinfo=timezone.utc),
            }
        ]
    )
    _install_fake_resolver(monkeypatch, [], backend)
    final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w4", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    files = (final.get("result") or {}).get("files") or []
    assert [f.get("name") for f in files] == ["report.html"]
    assert files[0]["path"] == "/output/report.html"


def test_sandbox_down_worker_falls_back_in_memory(monkeypatch):
    calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    _install_fake_resolver(
        monkeypatch, [], RuntimeError("sandbox server down")
    )
    final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w5", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    worker_kwargs, _agent = _worker_call(calls)
    assert worker_kwargs["backend"] is None
    assert any("in-memory file backend" in n for n in final.get("notes") or [])


def test_no_worker_version_runs_without_worker(monkeypatch):
    calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, None)
    resolver_calls: list = []
    _install_fake_resolver(monkeypatch, resolver_calls, _WorkerBackend())
    final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w6", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    # No worker build happened (no response_format call) and the
    # backend was never resolved.
    assert all(kw.get("response_format") is None for kw, _ in calls)
    assert resolver_calls == []
    assert any("no active AgentVersion" in n for n in final.get("notes") or [])


def test_no_subagents_declaration_runs_unchanged(monkeypatch):
    calls: list = []
    resolver_calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    _install_fake_resolver(monkeypatch, resolver_calls, _WorkerBackend())
    mission = dict(WORKER_MISSION)
    mission["execution"] = {
        "mode": "autonomous",
        "agent_id": "fault_investigator",
        "sandbox": False,
        "harness": {"flow_subgraph": {"enabled": False}},
    }
    final = run_mission(mission, INPUT, "exec_w7", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    assert resolver_calls == []
    assert all(kw.get("response_format") is None for kw, _ in calls)
    assert not any("Worker" in n for n in final.get("notes") or [])


# --- Step 5b (RAG): the lark_me mission's retrieval block + hook. ---

LARK_ME_RETRIEVAL = {
    "sources": ["documents"],
    "collection": "lark_worker_documents",
    "doc_limit": 5,
    "max_chars": 16384,
}

_RAG_DOCS = [
    {
        "doc_id": "doc-order-1",
        "title": "Quy trình xử lý đơn hàng",
        "content": "Đơn hàng được xử lý trong 2 ngày làm việc.",
        "source_doc_id": "doc-order-1",
        "source_version": 1,
        "source": "lark-doc",
        "source_ref": "lark-doc-abc",
    },
]


def _rag_mission(objective="Trả lời tin nhắn Lark."):
    return {
        "mission_id": "agent_lark_me_mission",
        "name": "Agent Lark Me Mission",
        "version": 1,
        "objective": objective,
        "execution": {
            "mode": "autonomous",
            "agent_id": "agent_lark_me",
            "sandbox": False,
            "retrieval": dict(LARK_ME_RETRIEVAL),
        },
        "capabilities": ["lark_messaging"],
        "agent_id": "agent_lark_me",
    }


def test_lark_me_yaml_declares_worker_retrieval():
    import pathlib

    import yaml

    mission = yaml.safe_load(
        pathlib.Path("seeds/missions/agent_lark_me_mission.yaml").read_text()
    )
    retrieval = (mission.get("execution") or {}).get("retrieval") or {}
    assert retrieval == LARK_ME_RETRIEVAL
    # The collection must match the worker config (QDRANT_WORKER_COLLECTION).
    from app.config import settings

    assert retrieval["collection"] == settings.qdrant_worker_collection


def test_retrieval_hook_queries_worker_collection_by_message(monkeypatch):
    from runtime.hooks import builtin
    from runtime.hooks.events import HookContext

    calls: list = []

    # Documents come from the rag MCP server's rag_vector_search since
    # PR #21 (infra.repositories moved there) — fake the client call.
    async def fake_search(query, *, collection_name=None, limit=10):
        calls.append((query, limit, collection_name))
        return {"docs": list(_RAG_DOCS)}

    monkeypatch.setattr("runtime.rag_mcp_client.arag_vector_search", fake_search)
    ctx = HookContext(
        execution_id="exec_rag_1",
        mission_id="agent_lark_me_mission",
        mission=_rag_mission(),
        # Lark runs have no asset_id — the query is the user's message.
        input={"message": "quy trình xử lý đơn hàng thế nào?"},
    )
    decision = builtin.retrieval_context(ctx)
    assert decision is not None
    block = decision.additional_context
    assert "[documents — rag-mcp:qdrant:lark_worker_documents]" in block
    assert "Quy trình xử lý đơn hàng" in block
    assert "Đơn hàng được xử lý trong 2 ngày làm việc." in block
    # The query is the user's message (not the mission objective) and
    # the worker collection is passed through.
    assert len(calls) == 1
    query, limit, collection_name = calls[0]
    assert "quy trình xử lý đơn hàng" in query
    assert "Trả lời tin nhắn Lark" not in query
    assert limit == 5
    assert collection_name == "lark_worker_documents"


def test_retrieval_hook_silent_when_no_docs_or_no_query(monkeypatch):
    from runtime.hooks import builtin
    from runtime.hooks.events import HookContext

    async def no_docs(query, *, collection_name=None, limit=10):
        return {"docs": []}

    monkeypatch.setattr("runtime.rag_mcp_client.arag_vector_search", no_docs)
    ctx = HookContext(
        execution_id="exec_rag_2",
        mission_id="agent_lark_me_mission",
        mission=_rag_mission(),
        input={"message": "quy trình xử lý đơn hàng thế nào?"},
    )
    # No docs: the hook still returns a block, marked "no records found".
    decision = builtin.retrieval_context(ctx)
    assert decision is not None
    assert "no records found" in decision.additional_context
    # No query text at all (no message, no request, no objective) stays silent.
    ctx_no_query = HookContext(
        execution_id="exec_rag_3",
        mission_id="agent_lark_me_mission",
        mission=_rag_mission(objective=""),
        input={},
    )
    assert builtin.retrieval_context(ctx_no_query) is None


def test_worker_mission_warns_when_rag_mcp_not_loaded(monkeypatch, caplog):
    """Node-level wiring for the RAG gate (option b): WORKER_MISSION
    declares a worker subagent, so the run needs the rag server — but
    no MCP server is configured in the test env, so the node must log
    one loud warning (and still succeed on the built-in tool)."""
    import logging

    calls: list = []
    _install_fake_agent(monkeypatch, calls)
    _install_fake_version(monkeypatch, _fake_worker_version())
    _install_fake_resolver(monkeypatch, [], _WorkerBackend())
    with caplog.at_level(logging.WARNING, logger="runtime.mission_graph"):
        final = run_mission(dict(WORKER_MISSION), INPUT, "exec_w8", session_id="sess-1")
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == "runtime.mission_graph" and r.levelno == logging.WARNING
    ]
    assert any(
        "RAG MCP tools not loaded" in msg
        and "RAG_MCP_SERVER_URL" in msg
        and "worker_rag" in msg
        for msg in warnings
    ), warnings
