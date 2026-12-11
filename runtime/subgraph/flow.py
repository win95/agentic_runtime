"""Flow-agent subgraphs (Direction C, 2026-11-15)."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from runtime.builtin_tools import BUILTIN_TOOL_NAMES
from runtime.context_budget import (
    ROUTE_INSTRUCTION_TOKENS,
    ROUTE_TODO_TOKENS,
    estimate_text_tokens,
    estimate_tokens,
    trim_text_to_token_budget,
)
from runtime.deep_agent import MAX_INPUT_JSON_BYTES, build_deep_agent, outcome_from_messages
from runtime.guest_output import GUEST_REPLY_TOOL_NAME, aextract_flow_guest_reply
from runtime.guest_result import apply_guest_result_to_state
from runtime.llm_factory import build_chat_model
from runtime.observability_resilience import (
    ainvoke_with_observability_fallback,
    filter_observability_errors,
)
from runtime.security import wrap_data
from runtime.session_history import trim_history_block_to_token_budget
from runtime.session_write_pending import aget_pending
from runtime.skills.map_plan import SkillMap
from runtime.subgraph.common import (
    GuestReplyCompleteError,
    ToolCallBudgetExceededError,
    ToolCallCap,
    last_text,
    next_in_order,
    tools_for_node,
)
from runtime.write_pipeline_runner import (
    acapture_quote_tools,
    amark_awaiting_confirm,
    pipeline_for_write_node,
)

if TYPE_CHECKING:
    from runtime.harness.schema import MissionHarness

logger = logging.getLogger(__name__)

# Rollout scope (pilot): hotel only. The mechanism is generic; the next
# mission adopts it once its map is verified against the compiler.

# Node executions per run (route calls + flow executions). A
# multi-request turn is route -> flow -> route -> flow, so 12 still
# leaves headroom over the old node compiler's cap.
MAX_FLOW_STEPS = 12

# Tool calls per flow execution. A flow covers several map nodes, so
# the flat 5 of the node compiler is too small: the v4b run showed
# policy-lookup alone spending 5 calls on search/read retries, and a
# booking flow legitimately needs check + quote + (on the confirm
# turn) create. 10 covers the observed paths with headroom; the
# budget still bounds a looping agent.
MAX_TOOL_CALLS_PER_FLOW = 10

# Route attempts per route node: 1 initial attempt + reprompts.
# 2 = one reprompt, then END + the clarification reply (the old
# behaviour). Configured per mission as
# ``harness.flow_subgraph.max_route_attempts``; the schema default
# mirrors this constant.
MAX_ROUTE_ATTEMPTS = 2

ROUTE_TOOL_NAME = "select_flow"
ROUTE_REPROMPT = (
    "Your route choice was missing or invalid. Call the select_flow "
    "tool exactly once with a single flow_id from the allowed list "
    "(END or WAIT only when appropriate). Do not guess a flow."
)
ROUTER_CLARIFICATION_REPLY = (
    "I am not sure I understood your request yet. Could you tell me "
    "whether you need help with a booking, payment, a lookup, or "
    "something else?"
)

# Phase 2 (§C4): fail-fast reply when a flow that needs the worker
# (it lists `task`) runs while no worker is available. The run ends
# here — FAILED, with the reason in errors — instead of letting the
# model call `task`, fail, and retry to the flow's tool-call cap.
# ``{reason}`` is the worker build note (or "no worker subagent is
# configured for this run"). The clear answer lives in the execution
# result; on a FAILED execution the Lark failure notice also reaches
# the chat (see docs/mission-runtime.md, phase 2).
WORKER_ABSENT_REPLY = (
    "Tôi chưa tạo được file bạn cần: worker xử lý file (lark-worker) "
    "hiện không khả dụng ({reason}). Bạn thử lại sau nhé."
)


async def _resolve_flow_worker(provider, extra_subagents):
    """Return ``(worker, status-note)`` for a flow that lists ``task``."""
    if provider is not None:
        worker, _backend, _started, note = await provider.resolve()
        return worker, note
    if extra_subagents:
        return extra_subagents[0], "Worker is available (pre-compiled)."
    return None, None


# The route node's declaration. Tolerant by design (the v4b root
# cause): the first token after FLOW: is the choice — bold markers
# (the model writes **FLOW:**, colon inside the bold), indentation
# and trailing explanation after the token are all accepted, because
# the model writes prose around its declaration. Tolerant is NOT
# ambiguous: a reply that declares two flows ("FLOW: a or FLOW: b")
# or hedges with an alternative ("... or FLOW: b") is not a vote for
# the first token — it is no choice at all, and the router ends the
# turn instead of misrouting on it (v5 review, point 1).
FLOW_RE = re.compile(r"(?m)^[ \t]*(?:\*\*)?FLOW\s*:\s*(?:\*\*)?\s*([A-Za-z0-9_-]+)")
_FLOW_COUNT_RE = re.compile(r"\bFLOW\s*:", re.IGNORECASE)
_OR_FLOW_RE = re.compile(r"\bor\s+FLOW\s*:", re.IGNORECASE)
# The instruction's format template, echoed back as a declaration
# ("FLOW: <choice>", "FLOW: <flow-id>"). A placeholder is not a vote:
# the 3B model appends it after its real declaration, and counting it
# made a single real choice look ambiguous. Drop those lines first.
_PLACEHOLDER_FLOW_LINE_RE = re.compile(r"(?m)^[ \t]*(?:\*\*)?FLOW\s*:\s*(?:\*\*)?\s*<[^>\n]*>\s*$")


def _without_template_echo(text: str | None) -> str:
    """The reply with placeholder declarations removed."""
    return _PLACEHOLDER_FLOW_LINE_RE.sub("", text or "")


def _is_ambiguous_flow_declaration(text: str | None) -> bool:
    """True when the reply declares more than one flow, or offers a"""
    if not text:
        return False
    text = _without_template_echo(text)
    if _OR_FLOW_RE.search(text):
        return True
    return len(_FLOW_COUNT_RE.findall(text)) > 1


@dataclass
class Flow:
    """One flow: a chain of map nodes run by a single agent."""

    id: str
    nodes: list = field(default_factory=list)
    resume_gated: bool = False
    tool_requires: dict[str, frozenset[str]] = field(default_factory=dict)

    @property
    def history_tokens(self) -> int | None:
        """Session-history budget the entry node declares (None = default)."""
        return self.nodes[0].history_tokens if self.nodes else None

    @property
    def ends_turn(self) -> bool:
        """True when the flow's last map node is marked terminal."""
        return bool(self.nodes) and bool(self.nodes[-1].terminal)

    @property
    def tools(self) -> list[str]:
        """Union of the steps' tools, order-preserving, deduplicated."""
        seen: list[str] = []
        for node in self.nodes:
            for name in node.tools or []:
                if name not in seen:
                    seen.append(name)
        return seen


def _tool_requires(nodes: list) -> dict[str, frozenset[str]]:
    """A flow's tool prerequisites, from its nodes' ``requires`` fields."""
    out: dict[str, set[str]] = {}
    flow_tools = {t for node in nodes for t in (node.tools or [])}
    for node in nodes:
        for req in node.requires or []:
            if req not in flow_tools:
                logger.debug(
                    "Flow: node %r requires %r, which is not a tool of "
                    "this flow — it can only be satisfied by a prior turn",
                    node.id,
                    req,
                )
        for tool in node.tools or []:
            out.setdefault(tool, set()).update(node.requires or [])
    return {tool: frozenset(reqs) for tool, reqs in out.items() if reqs}


def derive_flows(
    skill_map: SkillMap,
    resume_nodes: frozenset[str] | None = None,
) -> list[Flow]:
    """Group a map's nodes into flows."""
    if resume_nodes is None:
        resume_nodes = frozenset(n.id for n in skill_map.nodes if n.resume)
    start = skill_map.node_by_id(skill_map.start)
    entries: list[str] = []
    if start is not None:
        entries = [b.goto for b in start.branches if b.goto != skill_map.start]
    for node_id in resume_nodes:
        if skill_map.node_by_id(node_id) is not None and node_id not in entries:
            entries.append(node_id)
    covered: set[str] = set()
    flows: list[Flow] = []
    for entry in entries:
        if entry in covered:
            continue
        nodes = []
        cur: str | None = entry
        while cur is not None:
            if cur in covered:
                logger.warning(
                    "Flow: node %r already in another flow; stopping flow %r",
                    cur,
                    entry,
                )
                break
            node = skill_map.node_by_id(cur)
            if node is None:
                logger.warning("Flow: node %r not in map; stopping flow %r", cur, entry)
                break
            if node.id in resume_nodes and node.id != entry:
                # A resume node starts its own flow (its own entry,
                # above) — never walk into it from another flow.
                break
            nodes.append(node)
            covered.add(node.id)
            if node.terminal:
                break
            cur = next_in_order(skill_map, node.id)
        if nodes:
            flows.append(
                Flow(
                    id=entry,
                    nodes=nodes,
                    resume_gated=entry in resume_nodes,
                    tool_requires=_tool_requires(nodes),
                )
            )
    for node in skill_map.nodes:
        # The start node is the router, never a flow member.
        if node.id == skill_map.start:
            continue
        if node.id not in covered:
            logger.warning(
                "Flow: node %r not reachable from any route branch; running it as its own flow",
                node.id,
            )
            flows.append(
                Flow(
                    id=node.id,
                    nodes=[node],
                    resume_gated=node.id in resume_nodes,
                    tool_requires=_tool_requires([node]),
                )
            )
            covered.add(node.id)
    # A branch target that is neither inside its flow nor another
    # flow's entry is a jump this compiler cannot express — warn, do
    # not silently drop it (for hotel every branch target is in-flow
    # or an entry).
    entry_ids = {f.id for f in flows}
    for flow in flows:
        in_flow = {n.id for n in flow.nodes}
        for node in flow.nodes:
            for branch in node.branches:
                if branch.goto not in in_flow and branch.goto not in entry_ids:
                    logger.warning(
                        "Flow: branch %r -> %r in flow %r points outside "
                        "any flow; the flow agent cannot take it",
                        node.id,
                        branch.goto,
                        flow.id,
                    )
    return flows


def parse_flow(text: str | None) -> str | None:
    """The flow id the route node declared, or None — no FLOW: line,"""
    if not text:
        return None
    if _is_ambiguous_flow_declaration(text):
        return None
    match = FLOW_RE.search(text)
    return match.group(1) if match else None


def route_tool_spec(flow_ids: list[str]) -> dict:
    """OpenAI-style tool schema for structured flow selection."""
    enum = sorted(set(flow_ids)) + ["END", "WAIT"]
    return {
        "type": "function",
        "function": {
            "name": ROUTE_TOOL_NAME,
            "description": ("Pick exactly one flow to run next for this guest turn."),
            "parameters": {
                "type": "object",
                "properties": {
                    "flow_id": {
                        "type": "string",
                        "enum": enum,
                        "description": (
                            "One flow id from the catalog, END when "
                            "nothing remains, or WAIT when more guest "
                            "information is needed before routing."
                        ),
                    }
                },
                "required": ["flow_id"],
            },
        },
    }


def _allowed_route_ids(flow_ids: list[str]) -> frozenset[str]:
    return frozenset(flow_ids) | {"END", "WAIT"}


def eligible_flow_ids(flows: list[Flow], state: dict) -> list[str]:
    """Flow ids the router may still enter this turn (excludes visited)."""
    visited = set(state.get("visited") or [])
    return [flow.id for flow in flows if flow.id not in visited]


def append_unique_errors(errors: list[str], lines: list[str]) -> None:
    """Extend ``errors`` with new lines, without duplicates."""
    seen = set(errors)
    for line in lines or []:
        if line not in seen:
            errors.append(line)
            seen.add(line)


async def _maybe_await(value):
    """Await a test-seam result when it is awaitable, else return it."""
    if inspect.isawaitable(value):
        return await value
    return value


def parse_route_tool_call(message, allowed: frozenset[str]) -> str | None:
    """Flow id from a select_flow tool call, validated against ``allowed``."""
    for call in getattr(message, "tool_calls", None) or []:
        if isinstance(call, dict):
            name = call.get("name")
            args = call.get("args") or {}
        else:
            name = getattr(call, "name", None)
            args = getattr(call, "args", None) or {}
        if name != ROUTE_TOOL_NAME or not isinstance(args, dict):
            continue
        flow_id = args.get("flow_id")
        if not isinstance(flow_id, str) or not flow_id.strip():
            continue
        choice = flow_id.strip()
        if choice in allowed:
            return choice
    return None


def route_tool_results(
    reply, chosen: str | None, reasons: list[str] | None = None
) -> list[ToolMessage]:
    """One ToolMessage per tool call on a route reply, recording the"""
    if chosen is not None:
        content = f"route: {chosen}"
    else:
        content = "route rejected: " + ((reasons or ["invalid route choice"])[0])
    return [
        ToolMessage(
            content=content,
            tool_call_id=call.get("id") or "",
            name=call.get("name") or ROUTE_TOOL_NAME,
        )
        for call in (getattr(reply, "tool_calls", None) or [])
        if call.get("id")
    ]


def pair_orphan_tool_calls(messages: list) -> list:
    """Return ``messages`` with a placeholder ToolMessage inserted for any"""
    out: list = []
    index = 0
    changed = False
    while index < len(messages):
        message = messages[index]
        out.append(message)
        index += 1
        calls = getattr(message, "tool_calls", None) if isinstance(message, AIMessage) else None
        if not calls:
            continue
        answered: set[str] = set()
        while index < len(messages) and isinstance(messages[index], ToolMessage):
            answered.add(messages[index].tool_call_id)
            out.append(messages[index])
            index += 1
        for call in calls:
            call_id = call.get("id")
            if call_id and call_id not in answered:
                out.append(
                    ToolMessage(
                        content="(no result recorded for this tool call)",
                        tool_call_id=call_id,
                        name=call.get("name") or "",
                    )
                )
                changed = True
    return out if changed else messages


def parse_route_declaration(
    message,
    allowed: frozenset[str],
    *,
    reply_text: str | None = None,
) -> str | None:
    """Structured tool call first, then tolerant FLOW: text."""
    from_tool = parse_route_tool_call(message, allowed)
    if from_tool is not None:
        return from_tool
    text = reply_text
    if text is None:
        text = last_text([message])
    declared = parse_flow(text)
    if declared is None:
        return None
    return declared if declared in allowed else None


def flow_summary_line(flow: Flow, when: str | None, *, desc_limit: int) -> str:
    """One catalog line: id plus a single-line description from map data."""
    desc = (when or "").strip()
    if not desc and flow.nodes:
        desc = (flow.nodes[0].goal or "").strip()
    if desc:
        desc = " ".join(desc.split())
        if desc_limit > 0 and len(desc) > desc_limit:
            desc = desc[: max(0, desc_limit - 3)] + "..."
    if desc:
        return f"- {flow.id}: {desc}"
    return f"- {flow.id}"


def build_compact_flow_catalog(
    flows: list[Flow],
    when_by_entry: dict[str, str],
    max_tokens: int,
) -> str:
    """Flow list compiled from the skill map, trimmed to ``max_tokens``."""
    if max_tokens < 1:
        return ""
    for desc_limit in (160, 120, 80, 48, 24, 0):
        lines = [
            flow_summary_line(
                flow,
                when_by_entry.get(flow.id),
                desc_limit=desc_limit,
            )
            for flow in flows
        ]
        text = "\n".join(lines)
        if estimate_tokens(text) <= max_tokens:
            return text
    lines = [f"- {flow.id}" for flow in flows]
    while len(lines) > 1 and estimate_tokens("\n".join(lines)) > max_tokens:
        lines.pop()
    return "\n".join(lines)


#: State stand-ins for instructions that already served their model
#: call. The router reads state["messages"] on every later route call;
#: re-sending the full instructions re-sent the session history 2-3
#: more times per turn (MLflow 2026-12-10: ~6-16k tokens per round).
ROUTE_INSTRUCTION_STUB = (
    "(Routing instruction for this turn — already answered by the "
    "select_flow call below; the current instruction comes last.)"
)
FLOW_INSTRUCTION_STUB = (
    "Flow '{flow_id}' ran for this request (its instruction is omitted "
    "here); its tool calls and its reply follow."
)


def flow_instruction_stub(flow: Flow) -> HumanMessage:
    """The short stand-in a flow's instruction leaves in state."""
    return HumanMessage(content=FLOW_INSTRUCTION_STUB.format(flow_id=flow.id))


def compact_context_message(messages: list, original, stub_text: str) -> list:
    """``messages`` with ``original`` (by identity) replaced by a stub."""
    return [
        HumanMessage(content=stub_text) if message is original else message
        for message in messages
    ]


def route_history_after_flow_tokens(skill_map: SkillMap | None) -> int:
    """History budget of a route call after a flow ran (default 0)."""
    value = getattr(skill_map, "route_history_after_flow_tokens", None)
    return 0 if value is None else value


def build_route_instruction(
    state: dict,
    flows: list[Flow],
    when_by_entry: dict[str, str],
    *,
    max_tokens: int = ROUTE_INSTRUCTION_TOKENS,
    history_tokens: int | None = None,
) -> str:
    """Human prompt for the route model (catalog budget enforced)."""
    input_json = json.dumps(state.get("input_data") or {}, ensure_ascii=False)[
        :MAX_INPUT_JSON_BYTES
    ]
    prefix_lead = [
        "Route the guest's request to ONE flow. Read the conversation: "
        "what flows already did this turn is in their replies — route "
        "only what is still unhandled.",
        f"Execution input:\n{wrap_data('execution_input', input_json)}",
    ]
    from runtime.choice_reply import route_choice_line

    choice_line = route_choice_line(state.get("input_data"))
    if choice_line:
        prefix_lead.append(choice_line)
    # Mission runtime: the run's open todos are routing context. A
    # run that is not a user message (an active round) has nothing
    # else to route on — the skill's route goal says to pick the flow
    # from the open todos, so the router must see them. Budgeted
    # (ROUTE_TODO_TOKENS) so the flow catalog keeps its share; no
    # open todos -> no block, the prompt is unchanged.
    from runtime.mission_runtime import normalize_agent_todos, render_todo_block

    todo_block = render_todo_block(normalize_agent_todos(state.get("todos")))
    if todo_block:
        prefix_lead.append(
            wrap_data("open_todos", trim_text_to_token_budget(todo_block, ROUTE_TODO_TOKENS))
        )
    visited = state.get("visited") or []
    suffix = [
        "Already visited this turn: "
        + (", ".join(visited) if visited else "none")
        + " — do not pick a visited flow again.",
        (
            "Call the select_flow tool once with your single choice "
            "(a flow id, END, or WAIT). "
            "Backward compatibility: you may instead end with one line "
            "FLOW: <id> or FLOW: END or FLOW: WAIT."
        ),
    ]
    catalog_when = dict(when_by_entry)
    for flow in flows:
        if flow.id not in catalog_when and flow.resume_gated:
            catalog_when[flow.id] = (
                "the guest confirmed a booking in a previous turn "
                "(only when the session has prior turns)"
            )

    core_fixed = "\n\n".join(prefix_lead + ["Flows (choose one):\n{CATALOG}", *suffix])
    catalog_budget = max(48, max_tokens - estimate_tokens(core_fixed.replace("{CATALOG}", "")))
    catalog = build_compact_flow_catalog(flows, catalog_when, catalog_budget)

    assembled_no_history = "\n\n".join(prefix_lead + [f"Flows (choose one):\n{catalog}", *suffix])
    # The history trimmer counts real tokens, so the residual budget
    # must be real tokens too (else the slice is ~2x smaller in chars).
    tokens_no_history = estimate_text_tokens(assembled_no_history)

    history_block = (state.get("history_block") or "").strip()
    if history_tokens is not None:
        if history_tokens <= 0:
            history_block = ""
        else:
            history_block = trim_history_block_to_token_budget(history_block, history_tokens)
    history_intro = "Session history (prior turns):\n"
    intro_tokens = estimate_text_tokens(history_intro)
    history_token_budget = max(0, max_tokens - tokens_no_history - intro_tokens)

    def _assemble(cat: str, hist: str | None) -> str:
        block = list(prefix_lead)
        if hist is not None:
            block.append(f"{history_intro}{hist}")
        block.append(f"Flows (choose one):\n{cat}")
        block.extend(suffix)
        return "\n\n".join(block)

    trimmed_history: str | None = None
    if history_block:
        if history_token_budget > 0:
            trimmed_history = trim_history_block_to_token_budget(
                history_block, history_token_budget
            )
        else:
            trimmed_history = "(session history omitted to preserve the flow catalog)"

    text = _assemble(catalog, trimmed_history)
    while estimate_text_tokens(text) > max_tokens and catalog_budget > 48:
        catalog_budget = max(48, catalog_budget // 2)
        catalog = build_compact_flow_catalog(flows, catalog_when, catalog_budget)
        assembled_no_history = _assemble(catalog, None)
        tokens_no_history = estimate_text_tokens(assembled_no_history)
        history_token_budget = max(0, max_tokens - tokens_no_history - intro_tokens)
        if history_block and history_token_budget > 0:
            trimmed_history = trim_history_block_to_token_budget(
                history_block, history_token_budget
            )
        elif history_block:
            trimmed_history = "(session history omitted to preserve the flow catalog)"
        text = _assemble(catalog, trimmed_history)
    return text


def route_instruction_token_count(
    state: dict,
    flows: list[Flow],
    when_by_entry: dict[str, str],
    *,
    max_tokens: int = ROUTE_INSTRUCTION_TOKENS,
) -> int:
    return estimate_tokens(
        build_route_instruction(state, flows, when_by_entry, max_tokens=max_tokens)
    )


def classify_route_choice(
    declared: str | None,
    state: dict,
    by_id: dict[str, Flow],
    *,
    max_steps: int,
    steps: int,
    at_route: bool,
    reply_text: str = "",
) -> tuple[str | None, list[str], bool]:
    """Validate a route declaration."""
    if at_route and steps >= max_steps:
        return (
            "END",
            [f"Plan step cap ({max_steps} nodes) reached at 'route'"],
            False,
        )

    if declared is None:
        if _is_ambiguous_flow_declaration(reply_text):
            return (
                None,
                [
                    "Router declared an ambiguous flow (more than "
                    "one FLOW: line, or 'or FLOW:'); ending turn"
                ],
                False,
            )
        return (
            None,
            ["Router declared no flow (no FLOW: line); ending turn"],
            False,
        )

    if declared in ("END", "WAIT"):
        return "END", [], True

    if declared not in by_id:
        return (
            None,
            [f"Router declared unknown flow '{declared}'; ending turn"],
            False,
        )

    if declared in (state.get("visited") or []):
        return (
            None,
            [f"Router declared flow '{declared}' already visited this turn; ending turn"],
            False,
        )

    if by_id[declared].resume_gated:
        session_turns = len((state.get("session_history") or {}).get("turns") or [])
        if session_turns == 0:
            return (
                None,
                [f"Router declared resume-gated flow '{declared}' on a fresh turn; ending turn"],
                False,
            )
    return declared, [], True


def flow_builtin_exclusion(middleware: list, unhide: frozenset[str]) -> list:
    """The run's middleware with ``unhide`` removed from the agent-class"""
    if not unhide:
        return list(middleware)
    out: list = []
    for m in middleware:
        excluded = getattr(m, "_excluded", None)
        if getattr(m, "agent_class_default", False) and isinstance(excluded, frozenset):
            remaining = excluded - unhide
            if not remaining:
                continue
            narrowed = type(m)(excluded=remaining)
            narrowed.agent_class_default = True
            out.append(narrowed)
            continue
        out.append(m)
    return out


def use_flow_subgraph(
    mission_id: str | None,
    mapped_skills,
    execution_config: dict | None = None,
    *,
    harness: MissionHarness | None = None,
) -> bool:
    """True when harness enables the flow subgraph and has a mapped skill."""
    from runtime.harness.registry import use_flow_subgraph_harness

    return use_flow_subgraph_harness(mission_id, mapped_skills, execution_config, harness=harness)


def _tool_result_is_success(content) -> bool:
    """True when a tool result dict (or JSON) has no error field."""
    if isinstance(content, dict):
        return "error" not in content
    if isinstance(content, str):
        text = content.strip()
        if not text:
            return False
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return True
        return isinstance(parsed, dict) and "error" not in parsed
    return bool(content)


def flow_delivered_reply(messages: list, reply_tools: frozenset[str]) -> bool:
    """True when a reply tool succeeded in this flow's messages."""
    if not reply_tools:
        return False
    for message in messages or []:
        if not isinstance(message, ToolMessage):
            continue
        name = getattr(message, "name", "") or ""
        if name not in reply_tools:
            continue
        if _tool_result_is_success(getattr(message, "content", None)):
            return True
    return False


def _tool_names_called(messages: list) -> set[str]:
    names: set[str] = set()
    for message in messages or []:
        for call in getattr(message, "tool_calls", None) or []:
            if isinstance(call, dict) and call.get("name"):
                names.add(str(call["name"]))
        if isinstance(message, ToolMessage) and getattr(message, "name", ""):
            names.add(str(message.name))
    return names


def _flow_answer(added: list) -> str:
    """The flow agent's reply text — the guest's answer."""
    for message in reversed(added or []):
        if not isinstance(message, AIMessage):
            continue
        content = getattr(message, "content", "") or ""
        if isinstance(content, list):
            texts = [c.get("text", "") for c in content if isinstance(c, dict)]
            content = " ".join(t for t in texts if t)
        if not isinstance(content, str) or not content.strip():
            continue
        if content.strip().startswith("Flow '") and "stopped:" in content:
            continue
        stripped = "\n".join(
            line for line in content.splitlines() if not FLOW_RE.match(line)
        ).strip()
        if stripped:
            return stripped
    return ""


def _trace_flow(flow: Flow, messages: list, answer: str) -> dict:
    """Checklist audit for one flow execution."""
    called = _tool_names_called(messages)
    done: list[str] = []
    missing: list[str] = []
    for node in flow.nodes:
        node_tools = node.tools or []
        if not node_tools:
            (done if answer else missing).append(node.id)
        elif any(t in called for t in node_tools):
            done.append(node.id)
        else:
            missing.append(node.id)
    return {"flow": flow.id, "steps_completed": done, "steps_missing": missing}


class FlowState(TypedDict, total=False):
    """Graph state. ``answer`` is the guest-facing reply channel —"""

    messages: list
    current: str | None
    visited: list[str]
    declared_flow: str | None
    route_next: str | None
    steps: int
    errors: list[str]
    input_data: dict
    session_history: dict
    session_id: str
    history_block: str
    answer: str
    flow_messages: list
    flow_trace: list[dict]
    flow_answers: list[str]
    execution_id: str
    turn_complete: bool
    router_flow_used: str | None  # fast-router hint accepted on the first route
    # Mission-runtime todos (phase 3): the runtime's open todos, loaded
    # by deep_agent_node and carried into the flow that lists `task`
    # (see flow_instruction). The flow agent's own `write_todos`
    # updates land here too, so run_flow_subgraph_async can persist
    # them — plain key, so a flow that does not set it keeps the value.
    todos: list


def build_flow_subgraph(
    skill_map: SkillMap,
    tools: list,
    system_prompt: str,
    model_config=None,
    middleware=None,
    backend=None,
    skills=None,
    files=None,
    callbacks=None,
    trace_metadata: dict | None = None,
    trace_tags: list[str] | None = None,
    resume_nodes: frozenset[str] | None = None,
    prior_successful_tools: frozenset[str] = frozenset(),
    flow_executor=None,
    route_invoker=None,
    max_steps: int = MAX_FLOW_STEPS,
    max_tool_calls_per_flow: int = MAX_TOOL_CALLS_PER_FLOW,
    max_route_attempts: int = MAX_ROUTE_ATTEMPTS,
    pipeline_agent=None,
    extra_subagents: list | None = None,
    # Phase 2 (§C3): lazy worker provider — an object with
    # ``await resolve() -> (worker, backend, export_started_at, note)``
    # (see runtime/mission_graph._LazyWorkerSubagent). The subgraph
    # resolves it only when a routed flow lists `task`; other flows
    # never trigger a build. When set, ``extra_subagents`` is ignored
    # (legacy direct callers without a provider keep passing it).
    worker_subagent_provider=None,
    # Phase 3 (mission-runtime todos, §C8 half): the runtime's open
    # todos, as [{content, status}]. Only a flow that lists `task`
    # is shown them (in flow_instruction) — that is the todo block
    # the flow agent copies into the worker's task instruction. Other
    # flows never see them. None = no todos (old callers unchanged).
    todos: list | None = None,
):
    """Compile a SkillMap into a LangGraph of flow agents + one router."""
    from runtime.mission_runtime import normalize_agent_todos, render_todo_block

    # Phase 3: the runtime's open todos, normalized once for the
    # flow_instruction block below. An empty list renders nothing.
    _flow_todos = normalize_agent_todos(todos)
    flows = derive_flows(skill_map, resume_nodes=resume_nodes)
    pipelines = list(skill_map.pipelines or [])
    reply_tools = frozenset(getattr(skill_map, "reply_tools", None) or [])
    by_id = {flow.id: flow for flow in flows}
    tools_by_name = {getattr(t, "name", ""): t for t in tools}
    if pipeline_agent is None:
        from runtime.agents.base import BaseAgent

        pipeline_agent = BaseAgent("", {})
    route_base_model: object | None = None
    start = skill_map.node_by_id(skill_map.start)
    when_by_entry = {b.goto: b.when for b in (start.branches if start else [])}
    agent_cache: dict[str, object] = {}
    cap_cache: dict[str, ToolCallCap] = {}

    def flow_agent(flow: Flow, session_id: str = "", worker_subagent=None, worker_status=None):
        need_session_confirm = any(
            pipe.confirm_node in {n.id for n in flow.nodes} for pipe in pipelines
        )
        cache_key = (flow.id, session_id) if need_session_confirm else flow.id
        if cache_key not in agent_cache:
            node_tools = list(flow.tools)
            write_pipe = pipeline_for_write_node(pipelines, flow.id)
            if write_pipe and write_pipe.write_tool in node_tools:
                node_tools = [t for t in node_tools if t != write_pipe.write_tool]
            # The reply tool comes from the agent, not the compiler:
            # only a mission whose harness sets
            # guest_output.register_reply_tools gets it (hotel). Other
            # agents answer in free text — see the prompt + the answer
            # extraction in _run_flow below.
            reply_tool = pipeline_agent.guest_reply_tool()
            # deepagents built-ins named on a node (e.g. `task`) come
            # from middleware, not the tool list — they are unhidden
            # for this flow below instead of looked up here.
            flow_builtins = frozenset(node_tools) & BUILTIN_TOOL_NAMES
            flow_tools = ([reply_tool] if reply_tool is not None else []) + tools_for_node(
                tools, [t for t in node_tools if t not in flow_builtins]
            )
            for pipe in pipelines:
                if pipe.confirm_node in {n.id for n in flow.nodes}:
                    if session_id:
                        flow_tools.append(pipeline_agent.confirm_tool(session_id, pipe.id))
            names = list(flow.tools or [])
            if reply_tool is not None:
                names.append(GUEST_REPLY_TOOL_NAME)
            tool_names = ", ".join(names) if names else "none (text only)"
            reply_instruction = (
                "When ready, call reply_to_guest with the message for "
                "the guest in the guest's language (do not rely on "
                "free text alone). If you need information from the "
                "guest, ask via reply_to_guest and stop — that ends "
                "this flow's turn."
                if reply_tool is not None
                else "When ready, answer in free text — that ends this flow's turn."
            )
            steps = "\n".join(
                f"{i + 1}. {node.id}: {node.goal}"
                + (
                    f" (tools: {', '.join(node.tools)})"
                    if node.tools
                    else " (text only — no tools)"
                )
                for i, node in enumerate(flow.nodes)
            )
            extra = ""
            if flow.resume_gated:
                extra = (
                    "\n\nThis flow runs only because the guest already "
                    "confirmed in a previous turn — create the booking now "
                    "and report it."
                )
            # Phase 2 (§C3/§C4): which subagents ride in this flow
            # agent, and what the agent is told about the worker.
            # A resolved worker rides only in a flow that lists
            # `task` (its caller, _run_flow, resolved it); other
            # flows get none — nothing was built for them. Legacy
            # direct callers (no provider) keep the old behaviour:
            # the pre-compiled extra_subagents ride in every flow.
            if worker_subagent is not None:
                effective_subagents = [worker_subagent]
            elif worker_subagent_provider is None:
                effective_subagents = extra_subagents
            else:
                effective_subagents = None
            # Worker status in the prompt (§C4): only a flow that
            # lists `task` can call it, so only that flow is told.
            # Two states are distinguished — (a) not yet built cannot
            # appear here: _run_flow resolves the worker before the
            # agent is built, so by now it is either ready or failed;
            # (b) build failed never reaches this prompt either, the
            # flow fails fast first. The "unavailable" line below is
            # defense in depth for direct flow_agent callers.
            worker_line = ""
            if "task" in (flow.tools or []):
                if worker_subagent is not None:
                    worker_line = (
                        "\n\nWorker status: "
                        f"{worker_status or 'available'} — use the task "
                        'tool with subagent_type="lark-worker" when '
                        "this flow needs a file produced."
                    )
                elif effective_subagents:
                    worker_line = (
                        "\n\nWorker status: available (pre-compiled) — "
                        "use the task tool with "
                        'subagent_type="lark-worker" when this flow '
                        "needs a file produced."
                    )
                else:
                    worker_line = (
                        "\n\nWorker status: unavailable — do NOT call "
                        "the task tool; it cannot run without the "
                        "worker."
                    )
            # The cap goes FIRST (outermost): its budget raise must
            # escape HookMiddleware, which converts inner exceptions
            # into error ToolMessages — a swallowed raise would leave
            # the model looping on error messages instead of stopping.
            # It also enforces the flow's tool prerequisites, from the
            # map's ``requires`` fields.
            cap = ToolCallCap(
                max_calls=max_tool_calls_per_flow,
                tool_requires=flow.tool_requires,
                prior_successful_tools=prior_successful_tools,
            )
            cap_cache[flow.id] = cap
            agent_cache[cache_key] = build_deep_agent(
                flow_tools,
                system_prompt=(
                    f"{system_prompt}\n\nYou are executing ONE flow of a "
                    f"plan: flow '{flow.id}'. Work through these steps in "
                    f"order, skipping any that do not apply to this "
                    f"request:\n{steps}{extra}\n\nYou have ONLY these "
                    f"tools: {tool_names}. Do not call any "
                    f"other tool. Call the tools for a step as needed. "
                    f"{reply_instruction}{worker_line}"
                ),
                skills=skills,
                model_config=model_config,
                middleware=[
                    cap,
                    *flow_builtin_exclusion(middleware or [], flow_builtins),
                ],
                backend=backend,
                # Worker subagent (agent_lark_worker, B3, lazy phase 2):
                # the resolved worker for this flow (or the legacy
                # pre-compiled list) — None for flows that do not list
                # `task`, so no worker is built or attached for them.
                extra_subagents=effective_subagents,
            )
        return agent_cache[cache_key]

    def _route_tool_and_allowed(state: dict) -> tuple[dict, frozenset[str]]:
        eligible = eligible_flow_ids(flows, state)
        return route_tool_spec(eligible), _allowed_route_ids(eligible)

    async def _invoke_route(
        messages: list,
        config: dict,
        *,
        route_tool: dict,
    ) -> AIMessage:
        if route_invoker is not None:
            return await _maybe_await(route_invoker(messages, route_tool, config))
        nonlocal route_base_model
        if route_base_model is None:
            route_base_model = build_chat_model(model_config)
        bound = route_base_model.bind_tools(
            [route_tool],
            tool_choice=ROUTE_TOOL_NAME,
        )
        if config:
            reply = await bound.ainvoke(messages, config=config)
        else:
            reply = await bound.ainvoke(messages)
        if not isinstance(reply, AIMessage):
            reply = AIMessage(content=last_text([reply]))
        return reply

    async def _route_attempt(messages: list, config: dict, state: dict, steps: int):
        route_tool, allowed_ids = _route_tool_and_allowed(state)
        messages = pair_orphan_tool_calls(messages)
        reply = await _invoke_route(messages, config, route_tool=route_tool)
        reply_text = last_text(messages + [reply])
        declared = parse_route_declaration(reply, allowed_ids, reply_text=reply_text)
        route_next, reasons, ok = classify_route_choice(
            declared,
            state,
            by_id,
            max_steps=max_steps,
            steps=steps,
            at_route=True,
            reply_text=reply_text,
        )
        # Answer the route's own tool call(s) right away: the reply stays
        # in state["messages"] (later routes and the reprompt resend it),
        # and providers such as Anthropic reject a tool_use that is not
        # immediately followed by its tool_result.
        new_messages = (
            messages + [reply] + route_tool_results(reply, declared if ok else None, reasons)
        )
        return reply, new_messages, declared, route_next, reasons, ok

    def flow_instruction(state: dict, flow: Flow) -> str:
        input_json = json.dumps(state.get("input_data") or {}, ensure_ascii=False)[
            :MAX_INPUT_JSON_BYTES
        ]
        parts = [
            f"Flow '{flow.id}': work through its steps in order.",
            f"Execution input:\n{wrap_data('execution_input', input_json)}",
        ]
        history_block = state.get("history_block") or ""
        if history_block and flow.history_tokens is not None:
            history_block = (
                trim_history_block_to_token_budget(history_block, flow.history_tokens)
                if flow.history_tokens > 0
                else ""
            )
        if history_block:
            parts.append(f"Session history (prior turns):\n{history_block}")
        # Phase 3 (§C8 half): the todo block for the worker. Only a
        # flow that lists `task` gets it — the flow agent copies the
        # relevant todos into the task instruction when it delegates
        # to the worker, so the worker knows which step it is doing.
        # Built per run (not cached in the agent) so it never goes
        # stale across executions. History for the worker (H3) is NOT
        # part of this — the todo block is the only worker context
        # added in phase 3.
        if "task" in (flow.tools or []):
            todo_block = render_todo_block(_flow_todos)
            if todo_block:
                parts.append(
                    todo_block + "\nKhi gọi task cho worker, đưa các todo liên quan "
                    "vào instruction để worker biết nó đang làm bước nào."
                )
        return "\n\n".join(parts)

    def _config() -> dict:
        config: dict = {}
        if callbacks:
            config["callbacks"] = callbacks
        if trace_metadata:
            config["metadata"] = trace_metadata
        if trace_tags:
            config["tags"] = trace_tags
        return config

    def make_route_fn():
        async def _run_route(state: dict) -> dict:
            steps = int(state.get("steps") or 0) + 1
            eligible_ids = set(eligible_flow_ids(flows, state))
            route_flows = [f for f in flows if f.id in eligible_ids]
            errors = list(state.get("errors") or [])
            answer = state.get("answer") or ""
            # Fast-router hint (§10.3 of the router design doc): on the
            # FIRST route only, a hint the pre-worker router set in the
            # execution input is validated with the same classifier the
            # model route uses — a valid hint skips the route model
            # call entirely. A stale/unknown hint is recorded and the
            # model re-routes (the hint is a suggestion, not a command).
            # NOTE: `steps` was incremented just above (0 -> 1), so
            # `steps == 1` here IS the first route — the design doc's
            # "steps == 0" (counted before the increment).
            if steps == 1:
                hint = (state.get("input_data") or {}).get("router_flow")
                if hint:
                    route_next, reasons, ok = classify_route_choice(
                        hint,
                        state,
                        by_id,
                        max_steps=max_steps,
                        steps=steps,
                        at_route=True,
                    )
                    if ok and route_next != "END":
                        return {
                            "messages": list(state.get("messages") or []),
                            "current": "route",
                            "visited": list(state.get("visited") or []),
                            "declared_flow": hint,
                            "route_next": route_next,
                            "steps": steps,
                            "errors": errors,
                            "answer": answer,
                            "router_flow_used": hint,
                        }
                    append_unique_errors(
                        errors,
                        [f"Router hint '{hint}' rejected: {reasons[0] if reasons else 'invalid'}"],
                    )
            # After a flow ran this turn the router decides only what is
            # still unhandled: the flow's own messages (its tool calls +
            # reply) are in state["messages"], and the session history
            # it already routed on is not re-sent (map key
            # route_history_after_flow_tokens, default 0).
            ran_flow = bool(state.get("visited"))
            route_history = (
                route_history_after_flow_tokens(skill_map)
                if ran_flow
                else skill_map.route_history_tokens
            )
            route_instruction = HumanMessage(
                content=build_route_instruction(
                    state,
                    route_flows,
                    when_by_entry,
                    history_tokens=route_history,
                )
            )
            messages = list(state.get("messages") or []) + [route_instruction]
            config = _config()
            # Route attempts (harness max_route_attempts, default 2):
            # attempt 1 + a reprompt per failed attempt, up to the cap.
            # A failed attempt that hit the plan step cap ends at once
            # (no reprompt — the cap, not the reply, is the problem);
            # a failed last attempt ends with the clarification reply.
            # At the default 2 this is exactly the old behaviour
            # (attempt + one reprompt); at 1 there is no reprompt.
            new_messages = list(messages)
            declared = None
            route_next = "END"
            reasons: list[str] = []
            ok = False
            for attempt in range(1, max_route_attempts + 1):
                _, new_messages, declared, route_next, reasons, ok = await _route_attempt(
                    new_messages, config, state, steps
                )
                if ok:
                    break
                if reasons and reasons[0].startswith("Plan step cap"):
                    append_unique_errors(errors, reasons)
                    route_next = "END"
                    break
                if attempt >= max_route_attempts:
                    append_unique_errors(errors, reasons)
                    route_next = "END"
                    if not answer:
                        answer = ROUTER_CLARIFICATION_REPLY
                    break
                new_messages = new_messages + [HumanMessage(content=ROUTE_REPROMPT)]
            return {
                # The full routing instruction (input, todos, catalog,
                # history) served this call; later route calls build a
                # fresh one, so state keeps a short stand-in.
                "messages": compact_context_message(
                    new_messages, route_instruction, ROUTE_INSTRUCTION_STUB
                ),
                "current": "route",
                "visited": list(state.get("visited") or []),
                "declared_flow": declared,
                "route_next": route_next,
                "steps": steps,
                "errors": errors,
                "answer": answer,
            }

        return _run_route

    def make_flow_fn(flow: Flow):
        async def _run_flow(state: dict) -> dict:
            steps = int(state.get("steps") or 0) + 1
            # Context isolation (v5 review, point 3): the flow agent
            # must NOT see the router's instruction or its FLOW:
            # declarations — the model copies them into its own reply
            # ("FLOW: check" as the whole answer). It gets only the
            # mission prompt, what earlier flows already told the
            # guest this turn (their answer texts, never their raw
            # messages), and its own flow instruction. The full
            # history stays in state["messages"] for the router and
            # the trace — only the agent's INPUT is isolated.
            history = list(state.get("messages") or [])
            instruction = HumanMessage(content=flow_instruction(state, flow))
            prior_answers = list(state.get("flow_answers") or [])
            isolated: list = history[:1]
            if prior_answers:
                isolated.append(
                    HumanMessage(
                        content=(
                            "Earlier flows this turn already told the "
                            "guest:\n" + "\n---\n".join(prior_answers)
                        )
                    )
                )
            isolated.append(instruction)
            context_blobs = [
                isolated[0].content if isolated else "",
                instruction.content,
            ]
            config = _config()
            errors = list(state.get("errors") or [])
            session_id = state.get("session_id") or ""
            session_turns = len((state.get("session_history") or {}).get("turns") or [])
            auto_pipe = pipeline_for_write_node(pipelines, flow.id)
            if auto_pipe and session_id:
                # Phase F: the automated write runs through the async
                # runner twin (``ainvoke_idempotent_write``); an agent
                # without the async twin (test doubles) runs the sync
                # runner off-loop instead.
                awrite_pipeline = getattr(pipeline_agent, "awrite_pipeline", None)
                if callable(awrite_pipeline):
                    auto_answer, auto_errs, _raw = await awrite_pipeline(
                        auto_pipe,
                        session_id=session_id,
                        execution_id=state.get("execution_id") or "",
                        tools_by_name=tools_by_name,
                        session_turns=session_turns,
                    )
                else:
                    auto_answer, auto_errs, _raw = await asyncio.to_thread(
                        pipeline_agent.write_pipeline,
                        auto_pipe,
                        session_id=session_id,
                        execution_id=state.get("execution_id") or "",
                        tools_by_name=tools_by_name,
                        session_turns=session_turns,
                    )
                if auto_answer or auto_errs:
                    append_unique_errors(errors, auto_errs)
                    return {
                        "messages": history + [flow_instruction_stub(flow)],
                        "current": flow.id,
                        "visited": list(state.get("visited") or []) + [flow.id],
                        "declared_flow": None,
                        "route_next": None,
                        "steps": steps,
                        "errors": errors,
                        "answer": auto_answer or state.get("answer") or "",
                        "flow_messages": list(state.get("flow_messages") or []),
                        "flow_trace": list(state.get("flow_trace") or [])
                        + [
                            {
                                "flow": flow.id,
                                "steps_completed": ["automated_write"],
                                "steps_missing": [],
                            }
                        ],
                        "flow_answers": prior_answers + ([auto_answer] if auto_answer else []),
                        "turn_complete": False,
                    }
            # Phase 2 lazy worker (§C3) + absent-worker fail-fast (§C4):
            # a flow that lists `task` needs the worker. Resolve it
            # here — after the automated-write shortcut above (no agent
            # runs there) and before any executor/agent runs, so the
            # fail-fast below also covers the flow_executor seam. A
            # flow that does not list `task` never triggers a build.
            worker_for_flow = None
            worker_status = None
            if "task" in (flow.tools or []):
                worker_for_flow, worker_status = await _resolve_flow_worker(
                    worker_subagent_provider, extra_subagents
                )
                if worker_for_flow is None:
                    reason = worker_status or ("no worker subagent is configured for this run")
                    answer = WORKER_ABSENT_REPLY.format(reason=reason)
                    errors.append(f"Worker unavailable for flow '{flow.id}': {reason}")
                    logger.info(
                        "Flow %s: failing fast, worker unavailable: %s",
                        flow.id,
                        reason,
                    )
                    return {
                        "messages": history + [flow_instruction_stub(flow)],
                        "current": flow.id,
                        "visited": list(state.get("visited") or []) + [flow.id],
                        "declared_flow": None,
                        "route_next": None,
                        "steps": steps,
                        "errors": errors,
                        "answer": answer,
                        "flow_messages": list(state.get("flow_messages") or []),
                        "flow_trace": list(state.get("flow_trace") or [])
                        + [
                            {
                                "flow": flow.id,
                                "steps_completed": [],
                                "steps_missing": [n.id for n in flow.nodes],
                            }
                        ],
                        "flow_answers": prior_answers + [answer],
                        # The turn ends here: the answer above is what
                        # the guest gets (validate_results then FAILs
                        # the execution on the errors, so the Lark
                        # failure notice also reaches the chat).
                        "turn_complete": True,
                    }
            # Phase 3: the flow agent's final todos (via write_todos)
            # ride in the flow state so run_flow_subgraph_async can
            # persist them. The seam/exception paths have no agent
            # result — the state's todos survive as-is there.
            agent_result: dict | None = None
            if flow_executor is not None:
                new_messages = await _maybe_await(flow_executor(flow, state, isolated))
            else:
                agent = flow_agent(
                    flow,
                    session_id=session_id,
                    worker_subagent=worker_for_flow,
                    worker_status=worker_status,
                )
                cap_cache[flow.id].reset()
                payload: dict = {"messages": isolated}
                if files:
                    payload["files"] = files
                cap = cap_cache[flow.id]
                try:
                    if config:
                        result = await ainvoke_with_observability_fallback(
                            agent.ainvoke, payload, config=config
                        )
                    else:
                        result = await ainvoke_with_observability_fallback(agent.ainvoke, payload)
                    new_messages = result.get("messages") or []
                    agent_result = result
                except GuestReplyCompleteError:
                    new_messages = isolated
                except ToolCallBudgetExceededError as exc:
                    if cap.guest_reply_message:
                        new_messages = isolated
                        logger.info(
                            "Flow %s: ignoring tool budget tail after guest reply",
                            flow.id,
                        )
                    else:
                        errors.append(
                            f"Tool-call budget ({max_tool_calls_per_flow} calls) "
                            f"exceeded at flow '{flow.id}': {exc}"
                        )
                        new_messages = isolated + [
                            AIMessage(
                                content=(
                                    f"Flow '{flow.id}' stopped: the tool-call "
                                    f"budget for this flow is exhausted."
                                )
                            )
                        ]
            added = new_messages[len(isolated) :] if len(new_messages) >= len(isolated) else []
            reply_messages = (
                new_messages[len(isolated) :] if len(new_messages) > len(isolated) else added
            )
            cap = cap_cache.get(flow.id)
            if cap is not None and cap.guest_reply_message:
                reply_messages = added + [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "guest-reply-cap",
                                "name": "reply_to_guest",
                                "args": {"message": cap.guest_reply_message},
                            }
                        ],
                    )
                ]

            if pipeline_agent.guest_reply_tool() is not None:
                answer, _guard_notes = await aextract_flow_guest_reply(
                    reply_messages,
                    context_blobs=context_blobs,
                    session_id=state.get("session_id") or "",
                    input_data=state.get("input_data") or {},
                    tools_by_name=tools_by_name,
                    reprompt_invoke=None,
                    agent=pipeline_agent,
                )
            else:
                # No guest channel: the agent answers in free text —
                # the last AI message is the answer (tool outputs are
                # data, not replies).
                answer = last_text([m for m in reply_messages if isinstance(m, AIMessage)])
                _guard_notes = []
            for note in _guard_notes:
                logger.info("Flow %s guest-output guard: %s", flow.id, note)
            if session_id:
                flow_tool_set = set(flow.tools or [])
                for pipe in pipelines:
                    if set(pipe.quote_tools) & flow_tool_set:
                        await acapture_quote_tools(session_id, pipe, new_messages)
                    pending_payload = (await aget_pending(session_id, pipe.id) or {}).get(
                        "payload"
                    ) or {}
                    quoted = set((pending_payload.get("tools") or {}).keys())
                    if quoted >= set(pipe.quote_tools) and pipe.quote_tools:
                        await amark_awaiting_confirm(session_id, pipe)
            if steps >= max_steps:
                errors.append(f"Plan step cap ({max_steps} nodes) reached at flow '{flow.id}'")
            turn_complete = flow.ends_turn and flow_delivered_reply(new_messages, reply_tools)
            return {
                "messages": history + [flow_instruction_stub(flow)] + added,
                "current": flow.id,
                "visited": list(state.get("visited") or []) + [flow.id],
                "declared_flow": None,
                "route_next": None,
                "steps": steps,
                "errors": errors,
                "answer": answer or state.get("answer") or "",
                "flow_messages": list(state.get("flow_messages") or []) + added,
                "flow_trace": list(state.get("flow_trace") or [])
                + [_trace_flow(flow, new_messages, answer)],
                "flow_answers": prior_answers + ([answer] if answer else []),
                "turn_complete": turn_complete,
                # Phase 3: the agent's final todos (or the state's when
                # no agent ran) — run_flow_subgraph_async persists them.
                "todos": (
                    normalize_agent_todos(agent_result.get("todos"))
                    if agent_result is not None
                    else list(state.get("todos") or [])
                ),
            }

        return _run_flow

    def _route_flow(state: dict) -> str:
        if int(state.get("steps") or 0) >= max_steps:
            return "END"
        nxt = state.get("route_next")
        return nxt if nxt in by_id else "END"

    def _after_flow(state: dict) -> str:
        # At the step cap there is no point running the router again
        # for one more model call — end the turn.
        if int(state.get("steps") or 0) >= max_steps:
            return "END"
        if state.get("turn_complete"):
            return "END"
        return "route"

    graph = StateGraph(FlowState)
    graph.add_node("route", make_route_fn())
    for flow in flows:
        graph.add_node(flow.id, make_flow_fn(flow))
    graph.add_edge(START, "route")
    path_map = {flow.id: flow.id for flow in flows}
    path_map["END"] = END
    graph.add_conditional_edges("route", _route_flow, path_map)
    for flow in flows:
        graph.add_conditional_edges(flow.id, _after_flow, {"route": "route", "END": END})
    return graph.compile()


async def run_flow_subgraph_async(
    compiled,
    mission: dict,
    input_data: dict,
    session_history: dict | None = None,
    history_block: str = "",
    callbacks=None,  # noqa: ARG001 — forwarded via invoke config below
    skill_maps: list[SkillMap] | None = None,
    trace_metadata: dict | None = None,
    trace_tags: list[str] | None = None,
    session_id: str | None = None,
    execution_id: str | None = None,
    # Phase 3 (mission-runtime todos): the runtime's open todos. They
    # ride in the initial state (so a flow that lists `task` shows
    # them) and the outcome carries the final list back for
    # persistence — a flow that ran no agent leaves them unchanged.
    todos: list | None = None,
) -> dict:
    """Async twin of :func:`run_flow_subgraph` — same signature, same"""
    objective = mission.get("objective", "")
    # A bare option reply ("1") resolved against the bot's previous
    # question (runtime/choice_reply.py) — the router and flows read
    # the chosen option from execution_input.resolved_choice.
    from runtime.choice_reply import with_resolved_choice

    input_data = with_resolved_choice(input_data, session_history)
    input_json = json.dumps(input_data, ensure_ascii=False)[:MAX_INPUT_JSON_BYTES]
    prompt = (
        f"Mission: {mission.get('mission_id')}\n"
        f"Objective: {objective}\n"
        f"Input:\n{wrap_data('execution_input', input_json)}\n\n"
        "Follow the plan step by step and return a concise summary of "
        "what was done, citing the evidence gathered."
    )
    from runtime.mission_runtime import normalize_agent_todos as _normalize_todos

    initial_todos = _normalize_todos(todos)
    initial: dict = {
        "messages": [HumanMessage(content=prompt)],
        "current": None,
        "visited": [],
        "declared_flow": None,
        "route_next": None,
        "steps": 0,
        "errors": [],
        "input_data": input_data,
        "session_history": session_history or {},
        "session_id": session_id or "",
        "execution_id": execution_id or "",
        "history_block": history_block,
        "answer": "",
        "flow_messages": [],
        "flow_trace": [],
        "flow_answers": [],
        "turn_complete": False,
        "todos": list(initial_todos),
    }
    config: dict = {}
    if callbacks:
        config["callbacks"] = callbacks
    if trace_metadata:
        config["metadata"] = trace_metadata
    if trace_tags:
        config["tags"] = trace_tags
    ainvoke = getattr(compiled, "ainvoke", None)
    if ainvoke is not None:
        result = await ainvoke_with_observability_fallback(
            ainvoke, initial, config=config if config else None
        )
    else:
        # Sync-only compiled graph (test double): run invoke off-loop.
        result = await asyncio.to_thread(compiled.invoke, initial, config if config else None)
    flow_messages = result.get("flow_messages") or []
    outcome = outcome_from_messages(flow_messages, skill_maps=skill_maps)
    # The answer channel, not the message list: the summary is the
    # last flow agent's reply text. The route node's "FLOW: END" line
    # is never in flow_messages, so it cannot leak into the summary.
    answer = (result.get("answer") or "").strip()
    if answer:
        outcome["summary"] = answer
        outcome["evidence"] = [
            {
                "source": "guest",
                "kind": "guest_reply",
                "summary": answer,
                "stub": False,
            }
        ]
    else:
        # No flow produced a guest-facing reply: never fall back to
        # the raw message list — a flow agent's reply can be a bare
        # control line ("FLOW: check"), and that line must not become
        # the guest's answer (v5 review, point 2). An empty summary
        # plus the recorded errors says honestly that nothing was
        # answered.
        outcome["summary"] = ""
    # The graph's own visited path (flow ids) — plan_trace only sees
    # flows with tool calls, so the path is reported separately.
    outcome["visited_nodes"] = list(result.get("visited") or [])
    outcome["flow_trace"] = list(result.get("flow_trace") or [])
    # Phase 3: the final todo list — the last flow's agent state when
    # one ran, else the initial list (unchanged). deep_agent_node
    # persists this to the runtime's DB table.
    final_todos = result.get("todos")
    outcome["todos"] = (
        _normalize_todos(final_todos) if final_todos is not None else list(initial_todos)
    )
    graph_errors = filter_observability_errors(list(result.get("errors") or []))
    if not answer:
        visited = list(result.get("visited") or [])
        if not visited:
            graph_errors.append("Turn ended without executing any flow")
        elif not graph_errors:
            graph_errors.append("Turn completed flows but produced no guest-facing reply")
    if graph_errors:
        merged = graph_errors + list(outcome.get("errors") or [])
        deduped: list[str] = []
        append_unique_errors(deduped, merged)
        outcome["errors"] = deduped
    guest_input = input_data or {}
    if guest_input.get("channel") == "guest_api":
        result_payload = {**outcome, "answer": answer}
        new_result, new_evidence = apply_guest_result_to_state(
            result_payload,
            outcome.get("evidence") or [],
            execution_input=guest_input,
            session_id=session_id,
        )
        outcome.update(new_result)
        outcome["evidence"] = new_evidence
    return outcome


def run_flow_subgraph(
    compiled,
    mission: dict,
    input_data: dict,
    session_history: dict | None = None,
    history_block: str = "",
    callbacks=None,
    skill_maps: list[SkillMap] | None = None,
    trace_metadata: dict | None = None,
    trace_tags: list[str] | None = None,
    session_id: str | None = None,
    execution_id: str | None = None,
    todos: list | None = None,
) -> dict:
    """Sync wrapper over :func:`run_flow_subgraph_async` (same"""
    return asyncio.run(
        run_flow_subgraph_async(
            compiled,
            mission,
            input_data,
            session_history=session_history,
            history_block=history_block,
            callbacks=callbacks,
            skill_maps=skill_maps,
            trace_metadata=trace_metadata,
            trace_tags=trace_tags,
            session_id=session_id,
            execution_id=execution_id,
            todos=todos,
        )
    )
