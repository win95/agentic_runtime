"""Reply / worker fixes decided by tran 2026-12-10 (A–F).

A. Lark replies are never suppressed; results list the replies sent
   this run; the stored answer is what was actually delivered.
B. Worker token budget (cumulative real usage, estimate when absent):
   ~90% notice, partial result + stop reason on exhaustion.
C. Worker upload paths: output/x, /output/x, /tmp/output/x; ``..``
   refused; not-found lists the output dirs.
D. tavily_extract without query (full page, config cap); re-dispatch
   context (prior worker result + files + current date) appended to
   the `task` description.
E. Code-computed coverage + local-time turn header for status answers.
F. Bare option replies ("1") resolved against the bot's question.

No real keys, LLM or network.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import runtime.tools  # noqa: F401 — registers tools
from runtime.agents.registry import resolve_agent
from runtime.hooks.middleware import HookMiddleware
from runtime.hooks.registry import HookRegistry
from runtime.mission_runtime import WorkerBudget
from runtime.tools.registry import registry

INPUT = {
    "chat_id": "oc_home",
    "message_id": "om_in",
    "root_id": "om_root",
    "sender_id": {"open_id": "ou_1"},
    "message": "xuất CSV",
}


# --- A ---------------------------------------------------------------------


def _lark_agent(monkeypatch, outcomes):
    from runtime.integrations import lark_client

    sent = []

    def _reply(**kw):
        sent.append(kw)
        out = outcomes[len(sent) - 1]
        return out if "error" in out else {**out, "root_id": "om_root"}

    monkeypatch.setattr(lark_client, "reply_message", _reply)
    obj = resolve_agent("agent_lark_me", {})
    obj.execution_input = dict(INPUT)
    tool = obj.scope_tool(registry.get("lark_reply_message").tool, "lark-x", "agent_lark_me_mission")
    return obj, tool, sent


def test_a_ack_and_result_both_sent_and_answer_is_what_was_delivered(monkeypatch):
    obj, reply, sent = _lark_agent(
        monkeypatch, [{"message_id": "om_r1"}, {"message_id": "om_r2"}]
    )
    reply.invoke({"message_id": "om_in", "text": "Đã nhận, đang giao worker."})
    out = reply.invoke({"message_id": "om_in", "text": "File: gold.csv · 4 KB · https://m/x"})
    assert len(sent) == 2
    assert [r["message_id"] for r in out["replies_sent_this_run"]] == ["om_r1", "om_r2"]
    outcome = {
        "summary": "Tôi đã gửi file cho bạn (model claim)",
        "evidence": [{"kind": "guest_reply", "summary": "model claim"}],
    }
    note = obj.reconcile_outcome(outcome)
    assert outcome["summary"] == (
        "Đã nhận, đang giao worker.\n\nFile: gold.csv · 4 KB · https://m/x"
    )
    assert outcome["evidence"][0]["summary"] == outcome["summary"]
    assert note == "Lark delivery: 2 reply(s) sent, 0 not sent"


def test_a_failed_send_is_recorded_as_not_sent(monkeypatch):
    obj, reply, _ = _lark_agent(
        monkeypatch,
        [{"message_id": "om_r1"}, {"error": "lark reply_message raised: 230002"}],
    )
    reply.invoke({"message_id": "om_in", "text": "Đã nhận."})
    failed = reply.invoke({"message_id": "om_in", "text": "Kết quả: link ..."})
    assert "error" in failed
    # The failed reply is not in the sent list.
    assert [r["message_id"] for r in failed["replies_sent_this_run"]] == ["om_r1"]
    outcome = {"summary": "Đã gửi kết quả (claim)"}
    note = obj.reconcile_outcome(outcome)
    assert outcome["summary"].startswith("Đã nhận.")
    assert "KHÔNG gửi được tới Lark" in outcome["summary"]
    assert "Kết quả: link" in outcome["summary"]
    assert "claim" not in outcome["summary"]
    assert "1 reply(s) sent, 1 not sent" in note


def test_a_only_failures_say_nothing_was_delivered(monkeypatch):
    obj, reply, _ = _lark_agent(monkeypatch, [{"error": "boom"}])
    reply.invoke({"message_id": "om_in", "text": "x"})
    outcome = {"summary": "Đã trả lời"}
    obj.reconcile_outcome(outcome)
    assert outcome["summary"].startswith("[Chưa gửi được tin trả lời nào")


def test_a_no_reply_leaves_outcome_untouched(monkeypatch):
    obj, _, _ = _lark_agent(monkeypatch, [])
    outcome = {"summary": "free text"}
    assert obj.reconcile_outcome(outcome) is None
    assert outcome == {"summary": "free text"}
    # Base agents never change the outcome.
    base = resolve_agent("some_other_agent", {})
    assert base.reconcile_outcome({"summary": "s"}) is None


def test_a_foreign_target_still_refused(monkeypatch):
    _, reply, sent = _lark_agent(monkeypatch, [{"message_id": "om_r1"}])
    out = reply.invoke({"message_id": "om_foreign", "text": "x"})
    assert "error" in out and not sent


def test_a_skill_file_flow_says_ack_then_one_result():
    text = open("skills/agent-lark/SKILL.md", encoding="utf-8").read()
    assert "replies_sent_this_run" in text
    assert "MỘT tin xác nhận ngắn" in text and "MỘT tin kết quả" in text


# --- B ---------------------------------------------------------------------


class _Req:
    def __init__(self, messages=None, system_message=None):
        self.messages = list(messages or [HumanMessage(content="go")])
        self.system_message = system_message

    def override(self, **kw):
        return _Req(kw.get("messages", self.messages), self.system_message)


def _resp(tokens_in, tokens_out, *, tool_calls=None, usage=True, text=""):
    from langchain.agents.middleware.types import ModelResponse

    msg = AIMessage(content=text, tool_calls=tool_calls or [])
    if usage:
        msg.usage_metadata = {
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        }
    return ModelResponse(result=[msg])


def _worker(max_tokens=1000):
    parent = HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1")
    return HookMiddleware.for_subagent(
        parent, worker_budget=WorkerBudget(max_tool_calls=100, max_tokens=max_tokens)
    )


_CALL = [{"name": "tavily_search", "args": {"query": "q"}, "id": "c1"}]


def test_b_tokens_counted_from_usage_metadata_and_notice_at_90pct():
    worker = _worker(1000)
    seen = []

    def handler(req):
        seen.append(req)
        return _resp(450, 50, tool_calls=_CALL)

    worker.wrap_model_call(_Req(), handler)
    assert worker.worker_tokens_used == 500 and worker.worker_estimated_calls == 0
    assert not any("budget" in str(m.content).lower() for m in seen[-1].messages)
    worker.wrap_model_call(_Req(), lambda r: (seen.append(r), _resp(380, 20, tool_calls=_CALL))[1])
    assert worker.worker_tokens_used == 900
    # Third call: 90% reached -> the notice rides in this call's messages.
    worker.wrap_model_call(_Req(), lambda r: (seen.append(r), _resp(10, 10, tool_calls=_CALL))[1])
    notice = str(seen[-1].messages[-1].content)
    assert "900" in notice and "1000" in notice


def _tool(worker, name="minio_upload_file"):
    return worker._worker_budget_denial(name, "t1")


def test_b_exhaustion_returns_partial_result_with_stop_reason():
    worker = _worker(100)
    worker.worker_uploaded_files.append({"minio_key": "k", "filename": "a.csv"})
    worker.wrap_model_call(_Req(), lambda r: _resp(90, 20, tool_calls=_CALL, text="đã có 24 tháng"))
    # The call that crossed the cap STARTED under it: its tool (the
    # upload the notice asked for) still runs.
    assert _tool(worker) is None
    # One final call is granted with the exhausted notice; it still
    # asks for tools -> stop, and its tools are denied.
    seen = []
    out = worker.wrap_model_call(_Req(), lambda r: (seen.append(r), _resp(5, 5, tool_calls=_CALL))[1])
    assert "exhausted" in str(seen[-1].messages[-1].content)
    assert _tool(worker) is not None
    payload = json.loads(out.result[0].content)
    assert payload["files"] == [{"minio_key": "k", "filename": "a.csv"}]
    assert payload["stop_reason"] and worker.worker_stop_reason == payload["stop_reason"]
    assert "Partial result" in payload["summary"]
    # Any later call is stopped without calling the model.
    called = []
    out = worker.wrap_model_call(_Req(), lambda r: called.append(1))
    assert not called and json.loads(out.result[0].content)["stop_reason"]


def test_b_notice_fires_when_too_few_calls_left_to_finish():
    # 1000-token cap; calls grow (each re-sends the context). After two
    # calls (300 + 400 = 700, 70%) only 300 left = 0 calls of 400: the
    # notice must come now, not at 90%.
    worker = _worker(1000)
    worker.wrap_model_call(_Req(), lambda r: _resp(290, 10, tool_calls=_CALL))
    worker.wrap_model_call(_Req(), lambda r: _resp(390, 10, tool_calls=_CALL))
    seen = []
    worker.wrap_model_call(_Req(), lambda r: (seen.append(r), _resp(1, 1))[1])
    notice = str(seen[-1].messages[-1].content)
    assert "nearly exhausted" in notice and "70%" in notice and "0 model call(s) left" in notice


def test_d_extract_offset_reads_a_later_window(monkeypatch):
    from app.config import settings
    from runtime.tools.tavily_tools import tavily_extract

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(settings, "tavily_extract_page_chars", 50)
    raw = "a" * 100 + "b" * 50
    with patch("tavily.AsyncTavilyClient", return_value=_tavily_client(raw)):
        out = asyncio.run(tavily_extract.ainvoke({"urls": ["https://a"], "offset": 100}))
    page = out["pages"][0]
    assert page["content"] == "b" * 50 and page["offset"] == 100 and page["total_chars"] == 150


def test_b_estimate_only_without_usage_metadata():
    worker = _worker(10_000)
    worker.wrap_model_call(_Req(), lambda r: _resp(0, 0, usage=False, text="hello world " * 20))
    assert worker.worker_estimated_calls == 1 and worker.worker_tokens_used > 0


def test_b_defaults_and_main_agent_untouched():
    assert WorkerBudget.from_mission({}).max_tokens == 300000
    main = HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1")
    sentinel = object()
    assert main.wrap_model_call(_Req(), lambda r: sentinel) is sentinel


# --- C ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,api",
    [
        ("output/a.csv", "/output/a.csv"),
        ("a.csv", "/output/a.csv"),
        ("/output/a.csv", "/output/a.csv"),
        ("/tmp/output/a.csv", "/tmp/output/a.csv"),
    ],
)
def test_c_accepted_output_paths(path, api):
    from runtime.sandbox.paths import resolve_output_upload_path

    resolved, problem = resolve_output_upload_path(path)
    assert problem is None and resolved == api


@pytest.mark.parametrize("path", ["../etc/passwd", "output/../x", "/etc/passwd", "/tmp/x.csv", "data/a.csv"])
def test_c_rejected_paths(path):
    from runtime.sandbox.paths import resolve_output_upload_path

    resolved, problem = resolve_output_upload_path(path)
    assert resolved is None and problem


def test_c_not_found_lists_output_dirs(monkeypatch):
    from runtime.tools.minio_tools import bind_minio_upload_backend, minio_upload_file

    class _Backend:
        def download_files(self, paths):
            return [SimpleNamespace(path=p, content=None, error="file_not_found") for p in paths]

        def ls(self, root):
            if root == "/tmp/output":
                return SimpleNamespace(entries=[{"path": "/tmp/output/gold.csv", "is_dir": False}])
            return SimpleNamespace(entries=[])

    bound = bind_minio_upload_backend(
        minio_upload_file, _Backend(), agent_id="agent_lark_worker", session_id="s", execution_id="e"
    )
    out = bound.invoke({"path": "output/gold.csv"})
    assert "error" in out and "/tmp/output/gold.csv" in out["error"]


# --- D ---------------------------------------------------------------------


def _tavily_client(raw):
    client = MagicMock()
    client.extract = AsyncMock(return_value={"results": [{"url": "https://a", "raw_content": raw}], "failed_results": []})
    client.close = AsyncMock()
    return client


def test_d_extract_without_query_keeps_full_page_up_to_cap(monkeypatch):
    from app.config import settings
    from runtime.tools.tavily_tools import tavily_extract

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(settings, "tavily_extract_page_chars", 50)
    client = _tavily_client("x" * 120)
    with patch("tavily.AsyncTavilyClient", return_value=client):
        out = asyncio.run(tavily_extract.ainvoke({"urls": ["https://a"]}))
    assert "query" not in client.extract.await_args.kwargs or not client.extract.await_args.kwargs.get("query")
    page = out["pages"][0]
    assert len(page["content"]) == 50 and page["truncated"] is True and page["total_chars"] == 120


def _turn(eid, *, actions=("task", "lark_reply_message"), files=None, keys=(), summary="ok", at="2026-12-10T03:55:38"):
    return {
        "execution_id": eid,
        "status": "SUCCEEDED",
        "created_at": at,
        "summary": summary,
        "actions": list(actions),
        "files": files or [],
        "thread_keys": list(keys),
    }


CSV = "month,world_usd,sjc_vnd\n2024-10,2650,\n2024-11,2700,\n2024-12,2600,84\n"


def test_d_task_context_has_date_prior_result_and_files():
    from runtime.worker_context import task_context_block

    turns = [
        _turn("exec_old", keys=["om_other"], files=[{"name": "old.csv", "content": "a,b\n1,2\n"}]),
        _turn("exec_gold", keys=["om_root"], files=[{"name": "gold.csv", "size": 70, "content": CSV}]),
        _turn("exec_chat", actions=("lark_reply_message",)),
    ]
    now = datetime(2026, 12, 10, 7, 5, tzinfo=timezone.utc)
    block = task_context_block(turns, {"root_id": "om_root"}, now=now)
    assert "Thời điểm hiện tại: 2026-12-10 14:05 Asia/Saigon" in block
    assert "exec_gold" in block and "exec_old" not in block
    assert "2024-12,2600,84" in block
    assert "cột sjc_vnd: có 1/3, thiếu 2024-10..2024-11" in block


def test_d_no_worker_turn_gives_date_only():
    from runtime.worker_context import task_context_block

    block = task_context_block([_turn("e", actions=("lark_reply_message",))], {})
    assert "Thời điểm hiện tại" in block and "lần trước" not in block


def test_d_task_description_gets_context_once():
    main = HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1")
    main.task_context_block = "[Bối cảnh do runtime thêm]\nX"
    from langchain.agents.middleware import ToolCallRequest

    req = ToolCallRequest(
        tool_call={"name": "task", "args": {"description": "Tạo CSV", "subagent_type": "lark-worker"}, "id": "t1"},
        tool=None,
        state={},
        runtime=None,
    )
    new_req, args = main._task_with_context(req, "task", dict(req.tool_call["args"]))
    assert args["description"] == "Tạo CSV\n\n[Bối cảnh do runtime thêm]\nX"
    assert new_req.tool_call["args"]["description"] == args["description"]
    again, args2 = main._task_with_context(new_req, "task", dict(args))
    assert args2["description"].count("[Bối cảnh do runtime thêm]") == 1
    # Other tools and worker instances are untouched.
    _, other = main._task_with_context(req, "lark_reply_message", {"text": "x"})
    assert other == {"text": "x"}
    worker = HookMiddleware.for_subagent(main, worker_budget=WorkerBudget())
    worker.task_context_block = "Y"
    _, wargs = worker._task_with_context(req, "task", {"description": "d"})
    assert wargs == {"description": "d"}


def test_d_summarize_turn_keeps_actions_files_and_thread_keys():
    from runtime.session_history import render_turn, summarize_turn

    execution = SimpleNamespace(
        id="exec_1",
        status="SUCCEEDED",
        created_at=datetime(2026, 12, 10, 3, 55, 38),
        input={"message": "csv", "message_id": "om_in", "root_id": "om_root"},
        error=None,
    )
    result = SimpleNamespace(
        output={
            "answer": "File: gold.csv",
            "actions_taken": ["task", "lark_reply_message"],
            "files": [{"name": "gold.csv", "path": "/output/gold.csv", "content": CSV}],
            "worker_files": [{"filename": "gold.csv", "minio_key": "k/gold.csv", "url": "https://m/k"}],
        },
        evidence=[],
    )
    turn = summarize_turn(execution, result)
    assert turn["actions"] == ["task", "lark_reply_message"]
    assert turn["thread_keys"] == ["om_in", "om_root"]
    assert turn["files"][0]["url"] == "https://m/k" and turn["files"][0]["content"] == CSV
    text = render_turn(turn, 1)
    # Local time in the header; file content is not rendered.
    assert "2026-12-10 10:55 Asia/Saigon" in text and "2024-10" not in text


# --- E ---------------------------------------------------------------------


def test_e_status_summary_has_caveat_time_and_coverage_without_content():
    from runtime.worker_context import prior_work_summary

    turns = [_turn("exec_gold", files=[{"name": "gold.csv", "size": 70, "content": CSV}])]
    text = prior_work_summary(turns, {})
    assert "theo lần chạy gần nhất lúc HH:MM, chưa kiểm tra lại" in text
    assert "lúc 2026-12-10 10:55 Asia/Saigon" in text
    assert "cột world_usd: đủ 3/3" in text
    assert "cột sjc_vnd: có 1/3, thiếu 2024-10..2024-11" in text
    assert "2650" not in text  # no file content in the prompt block
    assert prior_work_summary([_turn("c", actions=("lark_reply_message",))], {}) is None


def test_e_coverage_is_generic_for_any_table():
    from runtime.worker_context import file_coverage

    assert file_coverage("id;score\na;1\nb;\nc;\nd;4\n") == (
        "4 dòng (a..d); cột score: có 2/4, thiếu b..c"
    )
    assert file_coverage("# just a markdown report\n") is None


def test_e_skill_routes_status_questions_to_answer_with_caveat():
    text = open("skills/agent-lark/SKILL.md", encoding="utf-8").read()
    assert "theo lần chạy gần nhất lúc HH:MM, chưa kiểm tra lại" in text
    assert "không vào file chỉ để giao lại worker" in text


# --- F ---------------------------------------------------------------------

QUESTION = (
    "Tôi chưa tạo được file.\n- **Lý do:** hết ngân sách.\n"
    "Bạn chọn một trong hai cách:\n"
    "1. Tôi chạy lại với ngân sách tool lớn hơn.\n"
    "2. Bạn gửi sẵn số liệu, tôi xuất CSV từ đó."
)


def test_f_numeric_reply_resolves_against_previous_question():
    from runtime.choice_reply import with_resolved_choice

    history = {"turns": [_turn("exec_q", summary=QUESTION, keys=["om_root"]), _turn("exec_x", summary="khác")]}
    out = with_resolved_choice({"message": "1", "root_id": "om_root"}, history)
    assert out["resolved_choice"] == {
        "choice": "1",
        "option": "Tôi chạy lại với ngân sách tool lớn hơn.",
        "question_execution_id": "exec_q",
    }
    # No thread ids: the latest turn is the question.
    out = with_resolved_choice({"message": " 2) "}, {"turns": [_turn("exec_q", summary=QUESTION)]})
    assert out["resolved_choice"]["option"].startswith("Bạn gửi sẵn số liệu")


@pytest.mark.parametrize("message", ["3", "1 cái", "chạy lại", "", None])
def test_f_non_choice_or_unknown_option_is_left_alone(message):
    from runtime.choice_reply import with_resolved_choice

    data = {"message": message}
    assert with_resolved_choice(data, {"turns": [_turn("exec_q", summary=QUESTION)]}) == data


def test_f_route_instruction_names_the_chosen_option():
    from runtime.subgraph.flow import Flow, build_route_instruction

    state = {
        "input_data": {
            "message": "1",
            "resolved_choice": {"choice": "1", "option": "Tôi chạy lại với ngân sách tool lớn hơn."},
        },
        "visited": [],
    }
    text = build_route_instruction(state, [Flow(id="file"), Flow(id="answer")], {"file": "f", "answer": "a"})
    assert "short reply choosing option 1" in text
    assert "Tôi chạy lại với ngân sách tool lớn hơn." in text
    assert "do not pick WAIT" in text
    plain = build_route_instruction({"input_data": {"message": "hi"}, "visited": []}, [Flow(id="answer")], {"answer": "a"})
    assert "short reply choosing option" not in plain


def test_f_flow_subgraph_carries_resolved_choice_into_state():
    from runtime.subgraph.flow import run_flow_subgraph_async

    captured = {}

    class _Compiled:
        def invoke(self, initial, config=None):  # noqa: ARG002
            captured.update(initial)
            return {"answer": "ok", "visited": ["file"], "flow_messages": []}

    asyncio.run(
        run_flow_subgraph_async(
            _Compiled(),
            {"mission_id": "m"},
            {"message": "1"},
            session_history={"turns": [_turn("exec_q", summary=QUESTION)]},
        )
    )
    assert captured["input_data"]["resolved_choice"]["choice"] == "1"
    assert "resolved_choice" in captured["messages"][0].content


# --- follow-ups 2026-12-10 (1) cache-aware token count ----------------------


def _resp_cache(input_tokens, output_tokens, *, details=None, top=None):
    from langchain.agents.middleware.types import ModelResponse

    msg = AIMessage(content="", tool_calls=_CALL)
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if details is not None:
        usage["input_token_details"] = details
    usage.update(top or {})
    msg.usage_metadata = usage
    return ModelResponse(result=[msg])


def test_cached_input_tokens_are_not_counted_but_reported():
    worker = _worker(1_000_000)
    # LangChain Anthropic shape: input_tokens includes cache read + write.
    worker.wrap_model_call(
        _Req(), lambda r: _resp_cache(1000, 50, details={"cache_read": 800, "cache_creation": 100})
    )
    assert worker.worker_tokens_used == (1000 - 800) + 50  # cache write still counts
    assert worker.worker_raw_tokens == 1050
    assert worker.worker_cached_tokens == 800
    assert worker.worker_cache_creation_tokens == 100


def test_provider_cache_field_names_are_read_from_top_level():
    worker = _worker(1_000_000)
    worker.wrap_model_call(
        _Req(), lambda r: _resp_cache(500, 10, top={"cache_read_input_tokens": 400})
    )
    assert worker.worker_tokens_used == 110 and worker.worker_cached_tokens == 400


def test_provider_without_cache_info_counts_everything():
    worker = _worker(1_000_000)
    worker.wrap_model_call(_Req(), lambda r: _resp_cache(500, 10))
    assert worker.worker_tokens_used == 510
    assert worker.worker_raw_tokens == 510 and worker.worker_cached_tokens == 0


def test_cache_read_larger_than_input_is_clamped():
    worker = _worker(1_000_000)
    worker.wrap_model_call(_Req(), lambda r: _resp_cache(100, 10, details={"cache_read": 999}))
    assert worker.worker_tokens_used == 10 and worker.worker_cached_tokens == 100


def test_cap_is_checked_against_the_counted_tokens_not_the_raw_ones():
    worker = _worker(300)
    for _ in range(5):  # raw 5 x 1010 >> cap, counted 5 x 60 = 300 only at the end
        worker.wrap_model_call(_Req(), lambda r: _resp_cache(1000, 10, details={"cache_read": 950}))
    assert worker.worker_raw_tokens == 5050 and worker.worker_tokens_used == 300
    assert worker._worker_final_call_granted is False  # cap reached only now


# --- (2) extract page size --------------------------------------------------


def test_extract_page_default_is_10000_in_config_and_env_example():
    from app.config import Settings

    assert Settings.model_fields["tavily_extract_page_chars"].default == 10000
    text = open(".env.example", encoding="utf-8").read()
    assert "\nTAVILY_EXTRACT_PAGE_CHARS=10000\n" in text


# --- (3) auto-upload of leftover output files --------------------------------


class _OutBackend:
    """Sandbox stand-in: /output listing (mtime filtered by the caller),
    /tmp/output via ls, and file download."""

    def __init__(self, output=None, tmp=None, baseline_tmp=()):
        self.files = dict(output or {})  # "/output/x" -> bytes
        self.tmp = dict(tmp or {})
        self.baseline_tmp = list(baseline_tmp)
        self.sizes_override = {}
        self.missing = set()
        self.downloaded = []

    def list_output_files_for_export(self, run_started_at, clock_skew=0.0):
        return (
            [{"path": p, "size": self.sizes_override.get(p, len(b))} for p, b in sorted(self.files.items())],
            [],
        )

    def ls(self, root):
        if root == "/tmp/output":
            names = list(self.baseline_tmp) + list(self.tmp)
            return SimpleNamespace(entries=[{"path": n, "is_dir": False} for n in names])
        return SimpleNamespace(entries=[])

    def download_files(self, paths):
        self.downloaded.extend(paths)
        out = []
        for p in paths:
            data = None if p in self.missing else (self.files.get(p) or self.tmp.get(p))
            out.append(
                SimpleNamespace(path=p, content=data, error=None if data is not None else "file_not_found")
            )
        return out


def _uploader(monkeypatch, backend, meter=None, **kw):
    from infra import minio_client
    from runtime.tools.minio_tools import bind_minio_upload_backend, minio_upload_file
    from runtime.worker_upload import WorkerAutoUploader

    stored = {}
    monkeypatch.setattr(minio_client, "upload_bytes", lambda key, data, content_type: stored.update({key: data}))
    monkeypatch.setattr(minio_client, "presigned_get_url", lambda key: f"https://minio.example/{key}")
    tool = bind_minio_upload_backend(
        minio_upload_file, backend, agent_id="agent_lark_worker", session_id="s1", execution_id="exec_1"
    )
    meter = meter or _worker(1000)
    return WorkerAutoUploader(tool, backend, run_started_at=1.0, meter=meter, **kw), meter, stored


def test_auto_upload_uploads_leftover_files_of_any_type(monkeypatch):
    backend = _OutBackend(output={"/output/report.html": b"<html>x</html>", "/output/data.bin": b"\x00\x01"})
    up, meter, stored = _uploader(monkeypatch, backend)
    uploads, errors = up.upload_new()
    assert errors == []
    assert sorted(u["filename"] for u in uploads) == ["data.bin", "report.html"]
    key = "artifacts/agents/agent_lark_worker/sessions/s1/executions/exec_1/report.html"
    assert stored[key] == b"<html>x</html>"
    entry = next(u for u in uploads if u["filename"] == "report.html")
    assert entry["minio_key"] == key and entry["url"] == f"https://minio.example/{key}" and entry["auto_uploaded"]
    # They land in the meter's list -> result.worker_files.
    assert {f["filename"] for f in meter.worker_uploaded_files} == {"data.bin", "report.html"}


def test_auto_upload_skips_files_the_worker_already_uploaded_and_never_repeats(monkeypatch):
    backend = _OutBackend(output={"/output/a.csv": b"a,b\n1,2\n", "/output/b.csv": b"c\n3\n"})
    meter = _worker(1000)
    meter.worker_uploaded_files.append({"minio_key": "k", "filename": "a.csv"})
    up, meter, stored = _uploader(monkeypatch, backend, meter=meter)
    uploads, _ = up.upload_new()
    assert [u["filename"] for u in uploads] == ["b.csv"]
    assert backend.downloaded == ["/output/b.csv"]
    again, _ = up.upload_new()  # a second `task` return: nothing new
    assert again == [] and backend.downloaded == ["/output/b.csv"]
    backend.files["/output/c.csv"] = b"z\n9\n"
    third, _ = up.upload_new()
    assert [u["filename"] for u in third] == ["c.csv"]


def test_auto_upload_tmp_output_ignores_files_from_before_the_worker(monkeypatch):
    backend = _OutBackend(baseline_tmp=["/tmp/output/old.csv"])
    up, meter, _ = _uploader(monkeypatch, backend)  # baseline taken here
    backend.tmp["/tmp/output/new.csv"] = b"n\n1\n"  # written by the worker later
    uploads, errors = up.upload_new()
    assert [u["filename"] for u in uploads] == ["new.csv"] and errors == []


def test_auto_upload_respects_size_cap_and_file_limit_and_reports_failures(monkeypatch, caplog):
    import logging

    backend = _OutBackend(
        output={"/output/big.csv": b"x", "/output/ok.csv": b"ok\n", "/output/gone.csv": b"g"}
    )
    backend.sizes_override["/output/big.csv"] = 10_000_000
    up, meter, _ = _uploader(monkeypatch, backend)
    backend.missing.add("/output/gone.csv")  # vanishes between listing and download
    with caplog.at_level(logging.WARNING, logger="runtime.worker_upload"):
        uploads, errors = up.upload_new()
    assert [u["filename"] for u in uploads] == ["ok.csv"]
    assert any("big.csv" in e and "byte cap" in e for e in errors)
    assert any("gone.csv" in e for e in errors)
    assert "byte cap" in caplog.text
    assert meter.worker_auto_upload_errors == errors
    # File-count limit.
    many = _OutBackend(output={f"/output/f{i}.txt": b"x" for i in range(5)})
    up2, _, _ = _uploader(monkeypatch, many, max_files=2)
    got, errs = up2.upload_new()
    assert len(got) == 2 and len(errs) == 3 and all("auto-uploads" in e for e in errs)


def test_task_result_gets_auto_uploaded_links_in_both_sync_and_async_paths(monkeypatch):
    from langchain.agents.middleware import ToolCallRequest
    from langgraph.types import Command

    backend = _OutBackend(output={"/output/gold.csv": b"m,v\n2026-01,1\n"})
    up, meter, _ = _uploader(monkeypatch, backend)
    from runtime.mission_runtime import resolve_mission_runtime

    mission = {
        "mission_id": "agent_lark_me_mission",
        "execution": {"mode": "autonomous", "subagents": [{"agent_id": "agent_lark_worker", "name": "lark-worker", "sandbox": True}]},
    }
    runtime_dict = resolve_mission_runtime(
        "agent_lark_me_mission", "lark-abc123", {"message": "x"}, mission=mission
    )
    caller = HookMiddleware(
        HookRegistry(), execution_id="e1", mission_id="agent_lark_me_mission",
        mission_runtime=runtime_dict, mission=mission,
    )
    caller.worker_shared["auto_uploader"] = up
    worker_json = json.dumps({"files": [], "summary": "Stopped: budget. Partial result."})

    def _task_handler(_req):
        return Command(update={"messages": [ToolMessage(content=worker_json, tool_call_id="t1")]})

    req = ToolCallRequest(
        tool_call={"name": "task", "args": {"description": "d", "subagent_type": "lark-worker"}, "id": "t1"},
        tool=None, state={}, runtime=None,
    )
    out = caller.wrap_tool_call(req, _task_handler)
    data = json.loads(out.update["messages"][0].content)
    assert data["files"][0]["filename"] == "gold.csv" and data["files"][0]["url"].startswith("https://")
    assert data["summary"].startswith("Stopped") and "auto_uploaded_note" in data
    # Async twin: nothing new -> content untouched, no second upload.
    async def _ahandler(_req):
        return Command(update={"messages": [ToolMessage(content=worker_json, tool_call_id="t1")]})

    out2 = asyncio.run(caller.awrap_tool_call(req, _ahandler))
    assert json.loads(out2.update["messages"][0].content) == json.loads(worker_json)
    assert backend.downloaded == ["/output/gold.csv"]
    # Other tools are never touched.
    caller2 = HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1")
    caller2.worker_shared["auto_uploader"] = SimpleNamespace(upload_new=lambda: pytest.fail("called"))
    assert caller2._merge_auto_uploads("lark_reply_message", "r") == "r"


def test_worker_instance_never_runs_the_auto_upload(monkeypatch):
    worker = _worker(1000)
    worker.worker_shared["auto_uploader"] = SimpleNamespace(upload_new=lambda: pytest.fail("called"))
    assert worker._merge_auto_uploads("task", "r") == "r"


def test_budget_stop_result_then_auto_upload_includes_the_file(monkeypatch):
    # The budget stop returns the partial JSON; the leftover file is then uploaded.
    from runtime.worker_upload import merge_into_task_output

    worker = _worker(10)
    worker.wrap_model_call(_Req(), lambda r: _resp(20, 5, tool_calls=_CALL))
    out = worker.wrap_model_call(_Req(), lambda r: _resp(1, 1, tool_calls=_CALL))
    stop_json = out.result[0].content
    merged = merge_into_task_output(
        stop_json,
        [{"minio_key": "k", "filename": "f.csv", "size": 3, "url": "https://m/k", "auto_uploaded": True}],
        [],
    )
    data = json.loads(merged)
    assert data["stop_reason"] and data["files"][0]["filename"] == "f.csv"
    assert merge_into_task_output("not json", [{"filename": "x"}], []) is None
