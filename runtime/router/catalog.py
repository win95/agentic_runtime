"""Skill-driven routing catalog for the fast router.

The catalog is the mission's skill map: every mapped skill contributes
its flows (via ``derive_flows``), so a new skill (skill file + mission
YAML → seed) appears in the catalog on the next request with no router
code change. The skill map is the single source of truth for "what this
mission can do".

Two facts the design doc's §4.1 describes loosely are pinned here:

* ``Skill.map`` is used directly — ``load_skills`` already ran
  ``parse_skill_map`` at load time (``runtime/skills/loader.py``); the
  catalog does not re-parse frontmatter.
* The execution's flow subgraph compiles only the FIRST mapped skill's
  map (``runtime/mission_graph.py:875`` — ``mapped_skills[0].map``).
  The catalog still lists every mapped skill's flows (the router must
  know what the mission's skills cover), but each flow carries
  ``executable`` — True only for the first mapped skill's flows.
  The ``router_flow`` hint is only sent for executable flows (§5.4);
  a flow from another mapped skill still yields ``execute`` (no hint),
  and the execution routes it by model within its own subgraph. Making
  a second mapped skill's flows actually run in the execution needs a
  map-merge change in the flow subgraph — out of scope for this build
  (see build notes).
"""

from __future__ import annotations

import logging
import re

from runtime.builtin_tools import BUILTIN_TOOL_NAMES
from runtime.skills.loader import select_skills
from runtime.subgraph.flow import derive_flows

logger = logging.getLogger(__name__)

# The default mode pattern — a mission overrides it via
# ``harness.router.mode_pattern``; the code only reads config.
DEFAULT_MODE_PATTERN = r"mode\s*==\s*([A-Za-z0-9_]+)"


def build_router_catalog(
    mission_dict: dict,
    input_data: dict | None = None,
    allowed_tools: list[str] | None = None,
    mode_pattern: str | None = None,
) -> dict:
    """Derive the routing catalog for one mission.

    Returns ``{"skills", "flows", "unmapped_skills", "mode_map",
    "primary_skill"}``. ``skills`` is per-skill (name, description,
    flows); ``flows`` is the flat list (id, skill, when, goal, tools,
    resume_gated, executable). ``primary_skill`` is the first mapped
    skill — the one the execution's flow subgraph runs. ``mode_pattern``
    extracts a scheduled mode (``mode == <name>``) from a flow's
    ``when`` clause; one capture group = the mode name.
    """
    mode_re = re.compile(mode_pattern or DEFAULT_MODE_PATTERN)
    selected = select_skills(mission_dict, input_data)
    skills_out: list[dict] = []
    flows_out: list[dict] = []
    unmapped: list[dict] = []
    mode_map: dict[str, str] = {}
    seen_flow_ids: dict[str, str] = {}
    primary_skill: str | None = None
    allowed = set(allowed_tools) if allowed_tools is not None else None

    for skill in selected:
        skill_map = getattr(skill, "map", None)
        if skill_map is None:
            unmapped.append(
                {"name": skill.name, "description": skill.description}
            )
            continue
        if primary_skill is None:
            primary_skill = skill.name
        start = skill_map.node_by_id(skill_map.start)
        when_by_entry = {
            branch.goto: branch.when
            for branch in (start.branches if start else [])
        }
        skill_flows: list[dict] = []
        for flow in derive_flows(skill_map):
            if flow.id in seen_flow_ids:
                logger.warning(
                    "Router catalog: duplicate flow id %r (skill %s wins: %s); "
                    "dropping the one from skill %s",
                    flow.id,
                    seen_flow_ids[flow.id],
                    flow.id,
                    skill.name,
                )
                continue
            if allowed is not None:
                # Built-ins (task, ...) are not registry tools: the run's
                # enforce_layer gate skips them too; the middleware owns them.
                missing = [
                    t for t in (flow.tools or [])
                    if t not in allowed and t not in BUILTIN_TOOL_NAMES
                ]
                if missing:
                    logger.warning(
                        "Router catalog: dropping flow %r (skill %s): "
                        "tools outside allowed_tools: %s",
                        flow.id,
                        skill.name,
                        missing,
                    )
                    continue
            seen_flow_ids[flow.id] = skill.name
            when = when_by_entry.get(flow.id)
            goal = ""
            if flow.nodes:
                goal = (flow.nodes[0].goal or "").strip()
            flow_dict = {
                "id": flow.id,
                "skill": skill.name,
                "when": when,
                "goal": goal,
                "tools": list(flow.tools or []),
                "resume_gated": bool(flow.resume_gated),
                "executable": skill.name == primary_skill,
            }
            skill_flows.append(flow_dict)
            flows_out.append(flow_dict)
            if when:
                match = mode_re.search(when)
                if match:
                    mode_map[match.group(1)] = flow.id
        skills_out.append(
            {
                "name": skill.name,
                "description": skill.description,
                "flows": skill_flows,
            }
        )
    return {
        "skills": skills_out,
        "flows": flows_out,
        "unmapped_skills": unmapped,
        "mode_map": mode_map,
        "primary_skill": primary_skill,
    }


def catalog_flow_ids(catalog: dict) -> frozenset[str]:
    """Flow ids in the catalog (for decision validation)."""
    return frozenset(flow["id"] for flow in catalog.get("flows") or [])


def catalog_skill_for_flow(catalog: dict, flow_id: str) -> str | None:
    """Skill owning a flow id, or None."""
    for flow in catalog.get("flows") or []:
        if flow["id"] == flow_id:
            return flow["skill"]
    return None


def catalog_flow_executable(catalog: dict, flow_id: str) -> bool:
    """True when the execution's flow subgraph can run this flow."""
    for flow in catalog.get("flows") or []:
        if flow["id"] == flow_id:
            return bool(flow.get("executable"))
    return False
