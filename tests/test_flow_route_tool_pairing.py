"""Flow router keeps tool_use / tool_result pairs valid (Anthropic rule).

Regression for the 2026-12-08 catch-up runs (exec_e9fb2d4d313f,
exec_ddbc13b9bcfb): the route node kept its own ``select_flow``
tool call in ``state["messages"]`` with no ToolMessage after it, so
the SECOND route call (after a flow) was rejected by Anthropic with
"tool_use ids were found without tool_result blocks immediately
after". OpenAI-compatible endpoints tolerate that; Anthropic does not.

No live LLM: the route model is either the ``route_invoker`` seam or
a fake chat model patched in for ``build_chat_model``; both enforce
the Anthropic pairing rule and raise on a violation.
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from runtime.skills.map_plan import MapBranch, MapNode, SkillMap
from runtime.subgraph.flow import ROUTE_TOOL_NAME, build_flow_subgraph, pair_orphan_tool_calls, route_tool_results


def assert_tool_pairs(messages: list) -> None:
    """Every AI tool call is answered by a ToolMessage in the messages
    directly after it (before any other message kind) — Anthropic's
    rule for tool_use / tool_result."""
    for index, message in enumerate(messages):
        calls = getattr(message, "tool_calls", None) if isinstance(message, AIMessage) else None
        if not calls:
            continue
        answered = set()
        j = index + 1
        while j < len(messages) and isinstance(messages[j], ToolMessage):
            answered.add(messages[j].tool_call_id)
            j += 1
        missing = [c["id"] for c in calls if c.get("id") not in answered]
        if missing:
            raise AssertionError(
                f"messages.{index}: tool_use ids were found without tool_result "
                f"blocks immediately after: {missing}"
            )


def _map():
    return SkillMap(
        skill_name="pairing",
        start="route",
        nodes=[
            MapNode(
                id="route",
                goal="route",
                tools=[],
                branches=[
                    MapBranch(when="guest wants to book", goto="check"),
                    MapBranch(when="guest wants a task", goto="find"),
                ],
            ),
            MapNode(id="check", goal="Collect stay dates", tools=[], branches=[], terminal=True),
            MapNode(id="find", goal="Collect task details", tools=[], branches=[], terminal=True),
        ],
    )


_ids = iter(range(10_000))


def _call(call_id: str, name: str) -> dict:
    return {"id": call_id, "name": name, "args": {}, "type": "tool_call"}


def _route_call(flow_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"toolu_{next(_ids)}",
                "name": ROUTE_TOOL_NAME,
                "args": {"flow_id": flow_id},
                "type": "tool_call",
            }
        ],
    )


def _flow_executor(flow, state, messages):  # noqa: ARG001
    # A flow that used a tool (paired) and answered without a reply
    # tool, so the turn is not complete and the router runs again.
    call_id = f"toolu_flow_{flow.id}"
    return messages + [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "t", "args": {}, "type": "tool_call"}],
        ),
        ToolMessage(content="ok", tool_call_id=call_id, name="t"),
        AIMessage(content=f"ran {flow.id}"),
    ]


class _StrictInvoker:
    """route_invoker that enforces the pairing rule on every call."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.seen: list[list] = []

    def __call__(self, messages, tool_spec, config):  # noqa: ARG002
        assert_tool_pairs(messages)
        self.seen.append(list(messages))
        return next(self.replies)


def test_route_tool_results_shape():
    reply = _route_call("check")
    [result] = route_tool_results(reply, "check")
    assert result.tool_call_id == reply.tool_calls[0]["id"]
    assert result.name == ROUTE_TOOL_NAME and result.content == "route: check"
    [rejected] = route_tool_results(reply, None, ["Router declared no flow"])
    assert rejected.content == "route rejected: Router declared no flow"
    assert route_tool_results(AIMessage(content="FLOW: check"), "check") == []


def test_history_guard_backfills_orphans_in_place():
    orphan = AIMessage(
        content="",
        tool_calls=[
            {"id": "a", "name": "x", "args": {}, "type": "tool_call"},
            {"id": "b", "name": "y", "args": {}, "type": "tool_call"},
        ],
    )
    history = [
        HumanMessage(content="q"),
        orphan,
        ToolMessage(content="done", tool_call_id="a", name="x"),
        HumanMessage(content="next"),
    ]
    with pytest.raises(AssertionError):
        assert_tool_pairs(history)
    fixed = pair_orphan_tool_calls(history)
    assert_tool_pairs(fixed)
    assert [type(m).__name__ for m in fixed] == [
        "HumanMessage", "AIMessage", "ToolMessage", "ToolMessage", "HumanMessage",
    ]
    assert fixed[3].tool_call_id == "b" and fixed[3].name == "y"
    assert history[3].content == "next" and len(history) == 4  # input untouched


def test_history_guard_returns_clean_history_unchanged():
    clean = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_call("a", "x")]),
        ToolMessage(content="r", tool_call_id="a", name="x"),
        AIMessage(content="answer"),
    ]
    assert pair_orphan_tool_calls(clean) is clean
    assert pair_orphan_tool_calls([]) == []


def test_route_guard_applies_to_stored_history(monkeypatch):
    """An orphan already in the route input (e.g. replayed history) is
    backfilled before the route model sees it."""
    stored = [
        HumanMessage(content="prompt"),
        AIMessage(content="", tool_calls=[_call("old", "x")]),
    ]
    invoker = _StrictInvoker([_route_call("END")])
    flow_map = _map()
    compiled = build_flow_subgraph(
        flow_map, tools=[], system_prompt="base", route_invoker=invoker
    )
    out = asyncio.run(
        compiled.ainvoke(
            {
                "messages": stored,
                "current": "",
                "visited": [],
                "declared_flow": None,
                "route_next": None,
                "steps": 0,
                "errors": [],
                "answer": "",
                "flow_messages": [],
                "flow_answers": [],
                "flow_trace": [],
                "input_data": {"message": "x"},
            }
        )
    )
    assert len(invoker.seen) == 1
    assert_tool_pairs(out["messages"])
