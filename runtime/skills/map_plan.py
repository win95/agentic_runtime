"""Skill maps — a skill's guidance as a plan the Deep Agent follows."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from runtime.context_budget import share_string_to_tokens
from runtime.write_pipeline_runner import WritePipeline, parse_pipelines

from runtime.builtin_tools import BUILTIN_TOOL_NAMES

logger = logging.getLogger(__name__)


@dataclass
class MapBranch:
    """One conditional jump: when ``when`` holds, go to ``goto``."""

    when: str
    goto: str


@dataclass
class MapNode:
    """One step of the plan: what to achieve, with which tools."""

    id: str
    goal: str = ""
    tools: list[str] = field(default_factory=list)
    branches: list[MapBranch] = field(default_factory=list)
    stop_when: str = ""
    terminal: bool = False
    resume: bool = False
    requires: list[str] = field(default_factory=list)
    # Token budget for the session-history block a flow shows its agent
    # when this node is the flow's ENTRY node. None = the run's whole
    # history budget (default); 0 = no history. Map data, so a flow that
    # never needs earlier turns does not pay for them on every call.
    # A plain int is an absolute token count; a string ("3/32", "0.30",
    # "30%") is a share of the context window, resolved at load time.
    history_tokens: int | None = None


@dataclass
class SkillMap:
    """A parsed skill map: an ordered node list plus its start node."""

    skill_name: str
    start: str
    nodes: list[MapNode] = field(default_factory=list)
    pipelines: list[WritePipeline] = field(default_factory=list)
    write_preconditions: dict[str, dict] = field(default_factory=dict)
    # Tool names that constitute a guest-facing reply for this skill (map
    # data — the flow compiler ends the turn after a terminal flow when
    # one succeeds, instead of re-running the router).
    reply_tools: list[str] = field(default_factory=list)
    # Token budget for the session history the ROUTER sees next to the
    # flow catalog. None = the router's default budget; 0 = the router
    # decides from the catalog + the execution input alone. Same value
    # forms as MapNode.history_tokens (int absolute, or a window-share
    # string like "3/32").
    route_history_tokens: int | None = None
    # Session-history budget of a route call AFTER a flow already ran
    # this turn. None = 0: that router call decides from the flow's own
    # messages + the catalog; the history it routed on is not re-sent.
    route_history_after_flow_tokens: int | None = None

    @property
    def node_ids(self) -> list[str]:
        return [node.id for node in self.nodes]

    def node_by_id(self, node_id: str) -> MapNode | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None


def _parse_token_budget(value, skill_name: str, what: str) -> int | None:
    """A token budget: non-negative int, window-share string, or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        logger.warning(
            "Skill %s: %s must be a non-negative integer or a window "
            "share like '3/32'; ignoring",
            skill_name,
            what,
        )
        return None
    if isinstance(value, int):
        if value < 0:
            logger.warning(
                "Skill %s: %s must be a non-negative integer or a window "
                "share like '3/32'; ignoring",
                skill_name,
                what,
            )
            return None
        return value
    if isinstance(value, str):
        resolved = share_string_to_tokens(value)
        if resolved is None:
            logger.warning(
                "Skill %s: %s must be a non-negative integer or a window "
                "share like '3/32'; ignoring",
                skill_name,
                what,
            )
            return None
        return resolved
    logger.warning(
        "Skill %s: %s must be a non-negative integer or a window "
        "share like '3/32'; ignoring",
        skill_name,
        what,
    )
    return None


def parse_skill_map(
    frontmatter: dict | None,
    skill_name: str,
    known_tools: set[str] | None = None,
) -> SkillMap | None:
    """Parse the ``map:`` frontmatter block into a SkillMap, or None."""
    if not isinstance(frontmatter, dict):
        return None
    raw = frontmatter.get("map")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning("Skill %s: 'map' must be a mapping; ignoring", skill_name)
        return None
    for key in raw:
        if key not in {
            "start", "nodes", "reply_tools", "pipelines",
            "write_preconditions", "route_history_tokens",
            "route_history_after_flow_tokens",
        }:
            logger.debug("Skill %s: ignoring unknown map key %r", skill_name, key)
    nodes_raw = raw.get("nodes")
    if not isinstance(nodes_raw, list) or not nodes_raw:
        logger.warning("Skill %s: 'map.nodes' must be a non-empty list; ignoring", skill_name)
        return None
    nodes: list[MapNode] = []
    seen_ids: set[str] = set()
    for entry in nodes_raw:
        if not isinstance(entry, dict):
            logger.warning("Skill %s: map node must be a mapping; skipping %r", skill_name, entry)
            continue
        node_id = entry.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            logger.warning("Skill %s: map node without a non-empty 'id'; skipping", skill_name)
            continue
        node_id = node_id.strip()
        if node_id in seen_ids:
            logger.warning(
                "Skill %s: duplicate map node id %r; keeping the first",
                skill_name, node_id,
            )
            continue
        seen_ids.add(node_id)
        for key in entry:
            if key not in {"id", "goal", "tools", "branches", "stop_when",
                           "terminal", "resume", "requires"}:
                logger.debug("Skill %s: ignoring unknown map node key %r", skill_name, key)
        goal = entry.get("goal")
        goal = str(goal).strip() if goal is not None else ""
        tools: list[str] = []
        tools_raw = entry.get("tools") or []
        if not isinstance(tools_raw, list):
            logger.warning(
                "Skill %s: node %r 'tools' must be a list; ignoring",
                skill_name, node_id,
            )
            tools_raw = []
        for tool in tools_raw:
            if not isinstance(tool, str) or not tool.strip():
                logger.warning(
                    "Skill %s: node %r has a non-string tool; dropping",
                    skill_name, node_id,
                )
                continue
            tool = tool.strip()
            # deepagents built-ins (task, ...) are not registry tools:
            # listing one on a node makes it available in that flow.
            if (
                known_tools is not None
                and tool not in known_tools
                and tool not in BUILTIN_TOOL_NAMES
            ):
                logger.warning(
                    "Skill %s: node %r names unknown tool %r; dropping it",
                    skill_name, node_id, tool,
                )
                continue
            if tool not in tools:
                tools.append(tool)
        branches: list[MapBranch] = []
        branches_raw = entry.get("branches") or []
        if not isinstance(branches_raw, list):
            logger.warning(
                "Skill %s: node %r 'branches' must be a list; ignoring",
                skill_name, node_id,
            )
            branches_raw = []
        for branch in branches_raw:
            if not isinstance(branch, dict):
                logger.warning(
                    "Skill %s: node %r branch must be a mapping; dropping",
                    skill_name, node_id,
                )
                continue
            when = branch.get("when")
            goto = branch.get("goto")
            if not isinstance(when, str) or not when.strip():
                logger.warning(
                    "Skill %s: node %r branch without 'when'; dropping",
                    skill_name, node_id,
                )
                continue
            if not isinstance(goto, str) or not goto.strip():
                logger.warning(
                    "Skill %s: node %r branch without 'goto'; dropping",
                    skill_name, node_id,
                )
                continue
            branches.append(MapBranch(when=when.strip(), goto=goto.strip()))
        stop_when = entry.get("stop_when")
        stop_when = str(stop_when).strip() if stop_when is not None else ""
        terminal = entry.get("terminal") is True
        resume = entry.get("resume") is True
        requires: list[str] = []
        requires_raw = entry.get("requires") or []
        if not isinstance(requires_raw, list):
            logger.warning(
                "Skill %s: node %r 'requires' must be a list; ignoring",
                skill_name, node_id,
            )
            requires_raw = []
        for tool in requires_raw:
            if not isinstance(tool, str) or not tool.strip():
                logger.warning(
                    "Skill %s: node %r has a non-string requires entry; dropping",
                    skill_name, node_id,
                )
                continue
            tool = tool.strip()
            if known_tools is not None and tool not in known_tools:
                logger.warning(
                    "Skill %s: node %r requires unknown tool %r; dropping it",
                    skill_name, node_id, tool,
                )
                continue
            if tool not in requires:
                requires.append(tool)
        history_tokens = _parse_token_budget(
            entry.get("history_tokens"), skill_name, f"node {node_id!r} history_tokens"
        )
        nodes.append(
            MapNode(id=node_id, goal=goal, tools=tools, branches=branches,
                    stop_when=stop_when, terminal=terminal, resume=resume,
                    requires=requires, history_tokens=history_tokens)
        )
    if not nodes:
        logger.warning("Skill %s: map has no usable nodes; ignoring", skill_name)
        return None
    # Second pass: a branch's goto must name a real node.
    for node in nodes:
        kept: list[MapBranch] = []
        for branch in node.branches:
            if branch.goto not in seen_ids:
                logger.warning(
                    "Skill %s: node %r branch targets unknown node %r; dropping it",
                    skill_name, node.id, branch.goto,
                )
                continue
            kept.append(branch)
        node.branches = kept
    start = raw.get("start")
    if not isinstance(start, str) or start.strip() not in seen_ids:
        if start is not None:
            logger.warning(
                "Skill %s: map 'start' %r is not a node id; using %r",
                skill_name, start, nodes[0].id,
            )
        start = nodes[0].id
    else:
        start = start.strip()
    reply_tools: list[str] = []
    reply_raw = raw.get("reply_tools") or []
    if isinstance(reply_raw, list):
        for tool in reply_raw:
            if not isinstance(tool, str) or not tool.strip():
                continue
            tool = tool.strip()
            if known_tools is not None and tool not in known_tools:
                logger.warning(
                    "Skill %s: map reply_tools lists unknown tool %r; dropping",
                    skill_name,
                    tool,
                )
                continue
            if tool not in reply_tools:
                reply_tools.append(tool)
    pipelines = parse_pipelines(raw.get("pipelines"), skill_name)
    pre_raw = raw.get("write_preconditions")
    write_preconditions: dict[str, dict] = {}
    if isinstance(pre_raw, dict):
        for tool_name, spec in pre_raw.items():
            if isinstance(tool_name, str) and isinstance(spec, dict):
                write_preconditions[tool_name.strip()] = dict(spec)
    return SkillMap(
        skill_name=skill_name,
        start=start,
        nodes=nodes,
        pipelines=pipelines,
        write_preconditions=write_preconditions,
        reply_tools=reply_tools,
        route_history_tokens=_parse_token_budget(
            raw.get("route_history_tokens"), skill_name, "map route_history_tokens"
        ),
        route_history_after_flow_tokens=_parse_token_budget(
            raw.get("route_history_after_flow_tokens"),
            skill_name,
            "map route_history_after_flow_tokens",
        ),
    )


def render_plan(skill_map: SkillMap) -> str:
    """Render a map as a compact plan block for the agent's instructions."""
    header = (
        f"Plan — skill '{skill_map.skill_name}'. Follow this plan; you may deviate "
        "when the evidence justifies it, but state why in your summary. At the end, "
        "report the plan nodes you visited and any deviations."
    )
    lines = [
        header,
        f"Start at '{skill_map.start}'. Default flow is the next node in order.",
    ]
    for node in skill_map.nodes:
        tools = ", ".join(node.tools) if node.tools else "none"
        line = f"- {node.id}: {node.goal} [tools: {tools}]"
        for branch in node.branches:
            line += f" — if {branch.when}, go to {branch.goto}"
        if node.stop_when:
            line += f" — stop when: {node.stop_when}"
        lines.append(line)
    return "\n".join(lines)


def compute_plan_trace(skill_map: SkillMap, called_tools: list[str]) -> dict:
    """Trace a run against a map, deterministically from tool calls."""
    ordered = list(dict.fromkeys(called_tools))
    tool_claims: dict[str, list[str]] = {}
    for node in skill_map.nodes:
        for tool in node.tools:
            tool_claims.setdefault(tool, []).append(node.id)
    visited: list[str] = []
    tools_by_node: dict[str, list[str]] = {}
    shared_tools: list[str] = []
    deviations: list[dict] = []
    for tool in ordered:
        claimants = tool_claims.get(tool)
        if claimants is None:
            deviations.append({"tool": tool})
            continue
        if len(claimants) > 1:
            shared_tools.append(tool)
            continue
        node_id = claimants[0]
        if node_id not in visited:
            visited.append(node_id)
        tools_by_node.setdefault(node_id, []).append(tool)
    skipped = [node.id for node in skill_map.nodes if node.id not in visited]
    return {
        "visited": visited,
        "tools_by_node": tools_by_node,
        "shared_tools": shared_tools,
        "skipped": skipped,
        "deviations": deviations,
    }


def plan_trace_note(skill_name: str, trace: dict) -> str:
    """One-line human summary of a plan trace, for execution notes."""
    parts: list[str] = []
    visited = trace.get("visited") or []
    if visited:
        parts.append("visited " + " -> ".join(str(v) for v in visited))
    shared = trace.get("shared_tools") or []
    if shared:
        parts.append(
            "shared tools (no node proven): " + ", ".join(str(t) for t in shared)
        )
    skipped = trace.get("skipped") or []
    if skipped:
        parts.append("skipped " + ", ".join(str(s) for s in skipped))
    deviations = trace.get("deviations") or []
    if deviations:
        parts.append(
            "deviation: "
            + ", ".join(f"{d.get('tool')} (not in map)" for d in deviations)
        )
    if not parts:
        return f"Plan ({skill_name}): no tools called"
    return f"Plan ({skill_name}): " + "; ".join(parts)
