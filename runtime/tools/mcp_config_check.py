"""Startup config-drift check: MCP capability maps vs seeded missions/skills."""

from __future__ import annotations

import logging
import pathlib
from dataclasses import dataclass, field

import yaml

from runtime.builtin_tools import BUILTIN_TOOL_NAMES

logger = logging.getLogger(__name__)

DEFAULT_MISSIONS_DIR = pathlib.Path(__file__).resolve().parents[2] / "seeds" / "missions"


class ConfigDriftError(RuntimeError):
    """Raised by :func:`run_startup_config_check` in strict mode."""


@dataclass
class DriftReport:
    """What the current config cannot serve, keyed for one log line."""

    map_fields: list[str] = field(default_factory=list)
    # tool -> ["mission M / skill S node N", ...]
    missing_tools: dict[str, list[str]] = field(default_factory=dict)
    # tool -> (capability, ["mission M / skill S node N", ...])
    ungranted_tools: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    # mission_id -> [capability, ...]
    unbacked_capabilities: dict[str, list[str]] = field(default_factory=dict)
    # mission_id -> [skill, ...]
    unknown_skills: dict[str, list[str]] = field(default_factory=dict)
    # mission_id -> [reason, ...]: the mission needs the RAG MCP server
    # (worker subagent and/or documents retrieval — see
    # mcp_adapter.effective_mcp_capabilities) but the rag server cannot
    # serve search_worker_documents: RAG_MCP_SERVER_URL empty, or
    # worker_rag missing from RAG_MCP_TOOL_CAPABILITIES. The run still
    # proceeds (warning, not a startup failure), but the worker then
    # has no search_worker_documents at all — the rag server is its
    # only source since PR #21 removed the built-in direct-Qdrant tool.
    rag_not_loaded: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (
            self.missing_tools
            or self.ungranted_tools
            or self.unbacked_capabilities
            or self.unknown_skills
            or self.rag_not_loaded
        )

    def format(self) -> str:
        fields = ", ".join(self.map_fields) or "MCP capability maps"
        parts: list[str] = []
        if self.missing_tools:
            items = "; ".join(
                f"{tool} (used by {', '.join(where)})"
                for tool, where in sorted(self.missing_tools.items())
            )
            parts.append(
                f"{len(self.missing_tools)} tool(s) not available (not built-in, "
                f"not mapped in {fields}; their map nodes are dropped): {items}"
            )
        if self.unbacked_capabilities:
            items = "; ".join(
                f"{mission}: {', '.join(caps)}"
                for mission, caps in sorted(self.unbacked_capabilities.items())
            )
            parts.append(f"capabilities with no tool behind them: {items}")
        if self.ungranted_tools:
            items = "; ".join(
                f"{tool} [capability {cap}] (used by {', '.join(where)})"
                for tool, (cap, where) in sorted(self.ungranted_tools.items())
            )
            parts.append(
                f"tool(s) whose capability the mission does not grant: {items}"
            )
        if self.unknown_skills:
            items = "; ".join(
                f"{mission}: {', '.join(skills)}"
                for mission, skills in sorted(self.unknown_skills.items())
            )
            parts.append(f"declared skills with no SKILL.md: {items}")
        if self.rag_not_loaded:
            items = "; ".join(
                f"{mission}: {', '.join(reasons)}"
                for mission, reasons in sorted(self.rag_not_loaded.items())
            )
            parts.append(
                "missions needing the RAG MCP server (worker subagent / "
                f"documents retrieval) but it will not load: {items}"
            )
        return (
            "Config drift: " + " | ".join(parts)
            + f". Fix the map(s) in .env (compare with .env.example: {fields})"
            " and recreate the services."
        )


def _mission_capabilities(data: dict) -> set[str]:
    caps = {str(c) for c in (data.get("capabilities") or []) if str(c).strip()}
    harness = data.get("harness")
    if isinstance(harness, dict):
        guest_output = harness.get("guest_output")
        if isinstance(guest_output, dict) and guest_output.get("register_reply_tools") is True:
            cap = guest_output.get("capability")
            if isinstance(cap, str) and cap.strip():
                caps.add(cap.strip())
    return caps


def load_seed_missions(missions_dir: pathlib.Path | None = None) -> list[dict]:
    """Raw mission dicts from ``seeds/missions/*.yaml`` (unreadable files skipped)."""
    directory = pathlib.Path(missions_dir) if missions_dir else DEFAULT_MISSIONS_DIR
    missions: list[dict] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Config drift check: skipping %s (%s)", path, exc)
            continue
        if isinstance(data, dict) and data.get("mission_id"):
            missions.append(data)
    return missions


def available_tools() -> tuple[dict[str, str], list[str]]:
    """``({tool_name: capability}, [map field names])`` the current config"""
    import runtime.tools  # noqa: F401  (registers built-in tools)
    from runtime.tools import mcp_adapter
    from runtime.tools.registry import registry

    tools = {
        entry.name: entry.capability
        for entry in registry.list()
        if not entry.origin.startswith("mcp")
    }
    fields: list[str] = []
    for server, (_, _, map_field) in mcp_adapter._MCP_SERVERS.items():
        fields.append(map_field.upper())
        for served, mapping in mcp_adapter._capability_map(server).items():
            tools[mapping.rename or served] = mapping.capability
    return tools, fields


def collect_drift(
    missions: list[dict],
    skills: dict,
    tools: dict[str, str],
    map_fields: list[str] | None = None,
    rag_config: dict | None = None,
) -> DriftReport:
    """Pure comparison (no I/O): see the module docstring for the rules."""
    from runtime.tools.mcp_adapter import effective_mcp_capabilities

    report = DriftReport(map_fields=list(map_fields or []))
    backed = set(tools.values())
    for mission in missions:
        mission_id = str(mission["mission_id"])
        caps = _mission_capabilities(mission)
        if rag_config is not None and "worker_rag" in effective_mcp_capabilities(mission):
            reasons: list[str] = []
            if not (rag_config.get("server_url") or "").strip():
                reasons.append(
                    "RAG_MCP_SERVER_URL is empty (rag server not configured)"
                )
            if not rag_config.get("worker_rag_mapped"):
                reasons.append(
                    "worker_rag is not mapped in RAG_MCP_TOOL_CAPABILITIES "
                    "(search_worker_documents will not register from the "
                    "rag server)"
                )
            if reasons:
                report.rag_not_loaded[mission_id] = reasons
        unbacked = sorted(caps - backed)
        if unbacked:
            report.unbacked_capabilities[mission_id] = unbacked
        declared = (mission.get("execution") or {}).get("skills") or []
        for skill_name in declared:
            skill = skills.get(str(skill_name))
            if skill is None:
                report.unknown_skills.setdefault(mission_id, []).append(str(skill_name))
                continue
            skill_map = getattr(skill, "map", None)
            if skill_map is None:
                continue
            refs: list[tuple[str, str]] = [
                (tool, f"{mission_id}/{skill.name} node {node.id}")
                for node in skill_map.nodes
                for tool in node.tools
            ] + [
                (tool, f"{mission_id}/{skill.name} reply_tools")
                for tool in skill_map.reply_tools
            ]
            for tool, where in refs:
                if tool in BUILTIN_TOOL_NAMES:
                    continue
                if tool not in tools:
                    bucket = report.missing_tools.setdefault(tool, [])
                    if where not in bucket:
                        bucket.append(where)
                elif caps and tools[tool] not in caps:
                    cap, bucket = report.ungranted_tools.setdefault(tool, (tools[tool], []))
                    if where not in bucket:
                        bucket.append(where)
    return report


def check_config_drift(missions_dir: pathlib.Path | None = None,
                       skills_dir: pathlib.Path | None = None) -> DriftReport:
    """Build a :class:`DriftReport` from the shipped seeds/skills and the"""
    from app.config import settings
    from runtime.skills.loader import load_skills

    tools, fields = available_tools()
    skills = {s.name: s for s in load_skills(skills_dir, validate_tools=False)}
    # worker_rag must be mapped on the RAG server's own map: that map
    # is the only way search_worker_documents registers (no built-in
    # copy since PR #21), so read it directly.
    from runtime.tools import mcp_adapter

    rag_config = {
        "server_url": settings.rag_mcp_server_url,
        "worker_rag_mapped": any(
            m.capability == "worker_rag"
            for m in mcp_adapter._capability_map("rag").values()
        ),
    }
    return collect_drift(
        load_seed_missions(missions_dir), skills, tools, fields, rag_config
    )


def run_startup_config_check(component: str) -> DriftReport | None:
    """Entry point for process startup (API lifespan, Celery worker_init)."""
    from app.config import settings

    if not settings.config_drift_check:
        return None
    try:
        report = check_config_drift()
    except Exception as exc:  # noqa: BLE001 — the check is advisory
        logger.warning("Config drift check skipped (%s): %s", component, exc)
        return None
    if report.ok:
        logger.info(
            "Config drift check (%s): MCP capability maps cover every "
            "seeded skill tool and mission capability", component,
        )
        return report
    message = f"[{component}] {report.format()}"
    logger.warning(message)
    if settings.config_drift_strict:
        raise ConfigDriftError(message)
    return report
