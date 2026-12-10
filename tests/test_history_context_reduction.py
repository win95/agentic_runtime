"""Session-history context reduction (2026-12-10) — no LLM, no network.

MLflow traces of mission-runtime rounds showed the session history at
37-53% of a round's input: one ~2-3k-token block sent 4-8 times per
round, with redundant parts. These tests pin each reduction:
(1) route calls after a flow do not re-send history, (2) compact prior
turn Input, (3) no long-term-memory retrieval for active rounds,
(4) no duplicated work-state outcome, (5) realistic token estimate for
the history caps, (6) whole-turn trimming that keeps the fence header.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from runtime.context_budget import estimate_text_tokens, estimate_tokens
from runtime.mission_runtime import ROUND_MODE, is_active_round_input, render_work_state_block
from runtime.session_history import (
    HISTORY_OMITTED_MARKER,
    cap_turns,
    history_turn_input,
    render_session_history,
    render_turn,
    summarize_turn,
    trim_history_block_to_token_budget,
)
from runtime.skills.map_plan import MapBranch, MapNode, SkillMap, parse_skill_map
from runtime.subgraph.flow import (
    FLOW_INSTRUCTION_STUB,
    ROUTE_INSTRUCTION_STUB,
    ROUTE_TOOL_NAME,
    build_flow_subgraph,
    run_flow_subgraph,
)

ROUND_INPUT = {
    "mode": ROUND_MODE,
    "message": "Vòng làm việc tự động của mission runtime active — không phải tin nhắn mới.",
    "mission_runtime": {"mission_id": "m", "session_id": "s", "thread_id": "s:m"},
    "mission_runtime_id": "rt1",
    "target_todo_id": 7,
    "sender_id": {"open_id": "ou_x"},
}
CHAT_INPUT = {
    "message": "Hôm nay tôi có rảnh lúc nào không?",
    "chat_id": "oc_1",
    "chat_type": "p2p",
    "message_id": "om_1",
    "sender_id": {"open_id": "ou_x", "user_id": "u1"},
    "mission_runtime": {"mission_id": "m", "session_id": "s"},
    "router_flow": "calendar-query",
    "router_prior_turns": [{"role": "user", "text": "Xin chào"}],
}


def _turn(i: int, result: str, *, prompt_input: str | None = "câu hỏi") -> dict:
    return {
        "execution_id": f"exec_{i}",
        "status": "SUCCEEDED",
        "created_at": f"2026-12-10T03:5{i}:00",
        "input": "{}",
        "prompt_input": prompt_input,
        "summary": result,
        "evidence_count": 1,
    }


# --- (5) token estimate -------------------------------------------------


def test_text_estimate_counts_ascii_and_non_ascii():
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens(None) == 0
    assert estimate_text_tokens("a" * 33) == 10  # 3.3 ASCII chars / token
    assert estimate_text_tokens("ạ" * 10) == 20  # 2 tokens / non-ASCII char
    assert estimate_text_tokens("ab" + "ế") == 3  # ceil(2 / 3.3 + 2)


def test_text_estimate_is_closer_to_measured_vietnamese_ratio():
    # MLflow: ~1.9 chars / real token on Vietnamese + JSON prompts.
    text = 'Bạn bận 17:00–17:30 hôm nay; phần còn lại rảnh. {"count": 1, "stub": false}' * 20
    real = len(text) / 1.9
    assert abs(estimate_text_tokens(text) - real) < abs(estimate_tokens(text) - real)
    assert estimate_text_tokens(text) > estimate_tokens(text)


def test_legacy_estimate_unchanged_for_other_budgets():
    assert estimate_tokens("a" * 40) == 10


def test_cap_turns_uses_the_realistic_estimate():
    long_vi = "Kết quả đã kiểm tra lịch rảnh bận hôm nay. " * 30  # ~1.3k chars
    turns = [_turn(i, long_vi) for i in range(4)]
    rendered = sum(estimate_tokens(render_turn(t, i + 1)) for i, t in enumerate(turns))
    limits = SimpleNamespace(max_turns=10, max_tokens=rendered + 10)
    kept, omitted = cap_turns(turns, limits=limits)
    # Under chars/4 all four fit; the realistic count drops the oldest.
    assert omitted >= 1 and kept[-1]["execution_id"] == "exec_3"


# --- (2) compact prior-turn Input ---------------------------------------


def test_active_round_turn_has_no_input():
    assert is_active_round_input(ROUND_INPUT)
    assert history_turn_input(ROUND_INPUT) is None


def test_chat_turn_keeps_only_the_user_message():
    assert history_turn_input(CHAT_INPUT) == "Hôm nay tôi có rảnh lúc nào không?"


def test_group_chat_turn_keeps_a_sender_hint():
    group = dict(CHAT_INPUT, chat_type="group")
    out = history_turn_input(group)
    assert "Hôm nay tôi có rảnh" in out and '"sender": "ou_x"' in out
    assert "oc_1" not in out and "router_prior_turns" not in out and "om_1" not in out


def test_other_mission_input_keys_are_kept():
    assert history_turn_input({"request": "khởi động lại worker"}) == "khởi động lại worker"
    out = history_turn_input({"mode": "remind_tasks", "recipients": ["ou_a"], "chat_id": "oc"})
    assert '"mode": "remind_tasks"' in out and '"recipients"' in out and "oc" not in out


def test_summarize_and_render_turn():
    execution = SimpleNamespace(
        id="exec_1", status="SUCCEEDED", created_at=None, input=ROUND_INPUT, error=None
    )
    result = SimpleNamespace(output={"answer": "Todo #7 đã xong."}, evidence=[1])
    turn = summarize_turn(execution, result)
    assert turn["prompt_input"] is None
    assert '"active_round"' in turn["input"]  # the full record is kept
    text = render_turn(turn, 1)
    assert "Input:" not in text and "Result: Todo #7 đã xong." in text
    # Turn dicts without prompt_input (older callers) still show Input.
    legacy = dict(turn)
    legacy.pop("prompt_input")
    assert "Input: {" in render_turn(legacy, 1)


# --- (4) work-state outcome dedupe --------------------------------------


def test_work_state_drops_outcome_already_shown():
    outcome = "**Todo #71 đã xong.**\n\nBận 17:00–17:30."
    state = {"last_outcome": outcome, "artifacts": []}
    shown = "**Todo #71 đã xong.** Bận 17:00–17:30."  # whitespace collapsed
    assert render_work_state_block(state, shown_last_result=shown) == ""
    assert "Kết quả lần trước" in render_work_state_block(state)
    assert "Kết quả lần trước" in render_work_state_block(state, shown_last_result="khác")


def test_work_state_dedupe_handles_truncated_result_and_keeps_artifacts():
    outcome = "x " * 1000
    shown = ("x " * 700).strip() + " … (truncated)"
    state = {
        "last_outcome": outcome,
        "artifacts": [{"filename": "a.csv", "minio_key": "k/a.csv", "size": 3}],
    }
    block = render_work_state_block(state, shown_last_result=shown)
    assert "Kết quả lần trước" not in block and "a.csv" in block


# --- (6) whole-turn trimming --------------------------------------------


def _block(n_turns: int = 4, *, ltm: bool = True, work_state: bool = True) -> str:
    turns = [_turn(i, f"Kết quả lượt {i}. " * 25) for i in range(n_turns)]
    text = render_session_history(turns, session_id="s1")
    if ltm:
        text += (
            "\n\nLong-term memory: earlier turn(s), retrieved by keyword.\n\n"
            '<data source="long_term_memory" id="ltm-1">\n[Turn 1] exec_old · SUCCEEDED\n'
            "Result: cũ\n</data>"
        )
    if work_state:
        text += (
            "\n\nViệc đang làm dở (mission runtime — tiếp tục từ lần trước):\n"
            "- File: a.csv — k/a.csv"
        )
    return text


def test_trim_under_budget_is_unchanged():
    text = _block()
    assert trim_history_block_to_token_budget(text, 100_000) == text


def test_trim_drops_whole_turns_oldest_first_and_keeps_header():
    text = _block()
    budget = estimate_text_tokens(text) // 2
    out = trim_history_block_to_token_budget(text, budget)
    assert estimate_text_tokens(out) <= budget
    assert out.startswith("Session history: 4 prior turn(s)")  # fence header kept
    assert re.search(r"\[Earlier turns omitted to fit the budget: \d+\]", out)
    assert "exec_3" in out and "exec_0" not in out  # newest kept, oldest dropped
    # No orphan fragments: every Result line sits inside a whole turn.
    for block in re.findall(r"<data[^>]*>.*?</data>", out, re.S):
        assert block.count("[Turn") == 1
    outside = re.sub(r"<data[^>]*>.*?</data>", "", out, flags=re.S)
    assert "Result:" not in outside
    assert "Việc đang làm dở" in out  # work state kept


def test_trim_drops_ltm_before_the_newest_turn_and_removes_its_intro():
    text = _block()
    newest_only = trim_history_block_to_token_budget(
        text, estimate_text_tokens(_block(1, ltm=False)) + 60
    )
    assert "exec_3" in newest_only
    assert "long_term_memory" not in newest_only and "Long-term memory:" not in newest_only


def test_trim_falls_back_to_newest_lines_when_state_alone_is_over():
    text = _block(1, ltm=False) + "\n" + "\n".join(f"- dòng {i}" for i in range(200))
    out = trim_history_block_to_token_budget(text, 120)
    assert estimate_text_tokens(out) <= 120 and out.endswith("- dòng 199")
    assert HISTORY_OMITTED_MARKER.split(":")[0] in out


# --- (1) route call after a flow ----------------------------------------


def _map(**extra) -> SkillMap:
    return SkillMap(
        skill_name="hist",
        start="route",
        nodes=[
            MapNode(
                id="route",
                goal="route",
                tools=[],
                branches=[
                    MapBranch(when="a", goto="check"),
                    MapBranch(when="b", goto="find"),
                ],
            ),
            MapNode(id="check", goal="Check", tools=[], branches=[], terminal=True),
            MapNode(id="find", goal="Find", tools=[], branches=[], terminal=True),
        ],
        **extra,
    )


def _route_call(flow_id: str, n: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"toolu_r{n}",
                "name": ROUTE_TOOL_NAME,
                "args": {"flow_id": flow_id},
                "type": "tool_call",
            }
        ],
    )


def _run(skill_map: SkillMap, history_block: str):
    seen_routes: list[list] = []
    seen_flows: list[list] = []
    replies = iter([_route_call("check", 1), _route_call("END", 2)])

    def invoker(messages, tool_spec, config):  # noqa: ARG001
        seen_routes.append(list(messages))
        return next(replies)

    def executor(flow, state, messages):  # noqa: ARG001
        seen_flows.append(list(messages))
        return messages + [AIMessage(content=f"Flow {flow.id} trả lời: bận 17:00–17:30.")]

    compiled = build_flow_subgraph(
        skill_map, tools=[], system_prompt="base", flow_executor=executor, route_invoker=invoker
    )
    out = run_flow_subgraph(
        compiled,
        {"mission_id": "m", "objective": "o"},
        {"message": "còn ngày mai thì sao?"},
        history_block=history_block,
        skill_maps=[skill_map],
    )
    return out, seen_routes, seen_flows


def test_route_after_flow_does_not_resend_history():
    history = _block(2, ltm=False, work_state=False)
    out, routes, flows = _run(_map(), history)
    assert out.get("visited_nodes") == ["check"]
    first, second = routes
    marker = "Kết quả lượt 1"
    assert any(marker in str(m.content) for m in first)  # first route sees history
    assert any(marker in str(m.content) for m in flows[0])  # the flow sees history
    assert not any(marker in str(m.content) for m in second)  # no copy after the flow
    texts = [str(m.content) for m in second]
    assert ROUTE_INSTRUCTION_STUB in texts
    assert FLOW_INSTRUCTION_STUB.format(flow_id="check") in texts
    assert any("Flow check trả lời" in t for t in texts)  # the router gets the answer
    assert any(isinstance(m, ToolMessage) for m in second)  # select_flow stays paired


def test_route_after_flow_history_budget_is_configurable():
    history = _block(2, ltm=False, work_state=False)
    _out, routes, _flows = _run(_map(route_history_after_flow_tokens=4000), history)
    assert any("Kết quả lượt 1" in str(m.content) for m in routes[1][-1:])
    assert isinstance(routes[1][-1], HumanMessage)


def test_map_parses_route_history_after_flow_tokens():
    frontmatter = {
        "map": {
            "start": "route",
            "route_history_after_flow_tokens": 256,
            "nodes": [
                {
                    "id": "route",
                    "goal": "route",
                    "tools": [],
                    "branches": [{"when": "a", "goto": "done"}],
                },
                {"id": "done", "goal": "done", "tools": [], "terminal": True},
            ],
        }
    }
    skill_map = parse_skill_map(frontmatter, "x")
    assert skill_map is not None and skill_map.route_history_after_flow_tokens == 256
    assert _map().route_history_after_flow_tokens is None


# --- (3) no long-term-memory retrieval for active rounds -----------------


def _run_recording_ltm(db_session, monkeypatch, input_data):
    from datetime import datetime

    import runtime.deep_agent as deep_agent_module
    from app.services import mission_service, session_service
    from runtime.mission_graph import run_mission
    from tests.test_sessions import _seed, _terminal_execution

    _seed()
    _terminal_execution(
        db_session,
        "exec-ltm-1",
        "sess-ltm",
        answer="ANSWER-ONE",
        created_at=datetime(2026, 12, 10, 3, 0, 0),
    )
    history = session_service.load_session_history(db_session, "sess-ltm", "exec-ltm-2")
    mission_dict = mission_service.mission_to_dict(
        mission_service.get_mission(db_session, "system_admin")
    )
    mission_dict["execution"]["mode"] = "autonomous"
    calls: list = []
    seen: dict = {}

    async def _recording_ltm(_sid, query, *, history_block="", shown_execution_ids=None, **_kw):
        calls.append(query)
        return history_block + "\n\nLTM-BLOCK"

    def fake_build(tools, system_prompt=None, **_kw):  # noqa: ARG001
        seen["system_prompt"] = system_prompt
        return object()

    def fake_run(agent, mission_arg, input_data, **_kw):  # noqa: ARG001
        return {
            "summary": "Done.",
            "evidence": [
                {"source": "deep_agent", "kind": "summary", "summary": "Done.", "stub": False}
            ],
            "actions_taken": [],
            "errors": [],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)
    monkeypatch.setattr("runtime.long_term_memory.apast_context_block", _recording_ltm)
    final = run_mission(
        mission_dict, dict(input_data), "exec-ltm-2", session_history=history, session_id="sess-ltm"
    )
    return final, calls, seen.get("system_prompt") or ""


def test_chat_turn_still_retrieves_long_term_memory(db_session, monkeypatch):
    final, calls, prompt = _run_recording_ltm(
        db_session, monkeypatch, {"request": "List the missions"}
    )
    assert final["status"] == "SUCCEEDED", final.get("errors")
    assert len(calls) == 1 and "LTM-BLOCK" in prompt and "ANSWER-ONE" in prompt


def test_active_round_skips_long_term_memory(db_session, monkeypatch):
    final, calls, prompt = _run_recording_ltm(
        db_session, monkeypatch, {"request": "List the missions", "mode": ROUND_MODE}
    )
    assert final["status"] == "SUCCEEDED", final.get("errors")
    assert calls == [] and "LTM-BLOCK" not in prompt
    assert "ANSWER-ONE" in prompt  # the session history itself is still shown
