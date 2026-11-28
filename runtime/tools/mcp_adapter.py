"""Generic MCP client adapter (Layer 5).

Loads tools from MCP servers configured ONLY by environment — one
URL/transport/capability map per server
(``<NAME>_MCP_SERVER_URL``, ``<NAME>_MCP_TRANSPORT``,
``<NAME>_MCP_TOOL_CAPABILITIES``; today ``lark`` and ``hotel``). No
hardcoded URL or token. Returns an empty list when no server is
configured or unreachable — MCP tools are an optional extension,
never a hard requirement.

Layer 4 (prompt-injection defense): MCP tools go through the same
registry permission check as built-in tools. Each MCP tool must be
mapped to a business capability in its server's
``<NAME>_MCP_TOOL_CAPABILITIES`` map (a JSON object {"tool_name":
"capability"} or {"tool_name": {"capability": ..., "read_only": ...,
"timeout_seconds": ..., "requires_approval": ...,
"destructive_target_args": [...]}}); a tool with no mapping is DENIED
and never handed to an agent, because an MCP server's tool descriptions
are untrusted prompt content (tool-description poisoning). A plain
string mapping registers the tool as a write (read_only=False) since
its side effects are unknown to this codebase; an object mapping may
declare read_only (and the other registry metadata) explicitly. An
object mapping may also carry an "as" field: the name the tool is
registered under in OUR registry (the official Lark MCP server's
snake-case names, e.g. ``task_v2_tasklist_list``, differ from our
``lark_*`` names, so the mapping renames them on load).

Sync entry point: langchain-mcp-adapters tools are async-only (no sync
``func``), but this runtime invokes the agent synchronously
(``run_deep_agent`` -> ``agent.invoke``), so a bare MCP tool raises
``NotImplementedError: StructuredTool does not support sync
invocation`` on first use. ``load_mcp_tools()`` therefore wraps each
tool with a sync ``func`` (fresh event loop per call) while keeping
the async coroutine for async callers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass

from langchain_core.tools import StructuredTool

from app.config import settings
from runtime.tools.registry import registry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ToolMapping:
    """One MCP tool's registry metadata, from a server's
    ``<NAME>_MCP_TOOL_CAPABILITIES`` map.

    A plain string mapping becomes a mapping with defaults (a write,
    60s timeout, approval required) — the old behavior. An object
    mapping may override any of these fields. ``rename`` ("as") is the
    name the tool registers under in our registry; None keeps the
    served name.
    """

    capability: str
    read_only: bool = False
    timeout_seconds: int = 60
    requires_approval: bool = True
    destructive_target_args: tuple[str, ...] = ()
    rename: str | None = None


# Keys an object mapping may carry; anything else is ignored with a
# warning (a typo'd key must not silently drop metadata).
_MAPPING_KEYS = frozenset(
    {
        "capability",
        "read_only",
        "timeout_seconds",
        "requires_approval",
        "destructive_target_args",
        "as",
    }
)


def _parse_mapping_value(name: str, value: object) -> _ToolMapping | None:
    """Parse one ``<NAME>_MCP_TOOL_CAPABILITIES`` value; None denies the tool."""
    if isinstance(value, str):
        if not value.strip():
            logger.warning("Denying MCP tool %s: empty capability string", name)
            return None
        return _ToolMapping(capability=value.strip())
    if not isinstance(value, dict):
        logger.warning(
            "Denying MCP tool %s: mapping must be a capability string "
            "or an object, got %s",
            name,
            type(value).__name__,
        )
        return None
    unknown = set(value) - _MAPPING_KEYS
    if unknown:
        logger.warning(
            "MCP tool %s: ignoring unknown mapping keys %s",
            name,
            sorted(unknown),
        )
    capability = value.get("capability")
    if not isinstance(capability, str) or not capability.strip():
        logger.warning(
            "Denying MCP tool %s: object mapping needs a non-empty "
            "'capability' string",
            name,
        )
        return None
    read_only = value.get("read_only", False)
    if not isinstance(read_only, bool):
        logger.warning(
            "Denying MCP tool %s: 'read_only' must be a boolean", name
        )
        return None
    timeout = value.get("timeout_seconds", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        logger.warning(
            "Denying MCP tool %s: 'timeout_seconds' must be a positive int",
            name,
        )
        return None
    requires_approval = value.get("requires_approval", True)
    if not isinstance(requires_approval, bool):
        logger.warning(
            "Denying MCP tool %s: 'requires_approval' must be a boolean",
            name,
        )
        return None
    targets = value.get("destructive_target_args", [])
    if not isinstance(targets, list) or not all(
        isinstance(t, str) for t in targets
    ):
        logger.warning(
            "Denying MCP tool %s: 'destructive_target_args' must be a "
            "list of strings",
            name,
        )
        return None
    rename = value.get("as")
    if rename is not None:
        if not isinstance(rename, str) or not rename.strip():
            logger.warning(
                "Denying MCP tool %s: 'as' must be a non-empty string",
                name,
            )
            return None
        rename = rename.strip()
    return _ToolMapping(
        capability=capability.strip(),
        read_only=read_only,
        timeout_seconds=timeout,
        requires_approval=requires_approval,
        destructive_target_args=tuple(targets),
        rename=rename,
    )


def _run_sync(coro):
    """Run a coroutine from sync code: a fresh event loop when none is
    running, else a worker thread with its own loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    outcome: dict = {}

    def _target() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 — re-raised below
            outcome["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _as_sync_tool(mcp_tool, name: str | None = None):
    """Wrap an async-only MCP tool so the sync agent can call it.

    ``name`` overrides the registered name (the "as" rename); the
    underlying tool object is still invoked, so its args schema and
    description travel with the rename.
    """
    tool_name = name or mcp_tool.name

    async def _coro(**kwargs):
        return await mcp_tool.ainvoke(kwargs)

    def _sync(**kwargs):
        return _run_sync(_coro(**kwargs))

    return StructuredTool.from_function(
        func=_sync,
        coroutine=_coro,
        name=tool_name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.args_schema,
    )


# Servers this adapter knows, and the settings fields each one reads.
# The field names are explicit (no dynamic prefix building) so a typo
# fails loudly at import time instead of silently reading nothing.
_MCP_SERVERS: dict[str, tuple[str, str, str]] = {
    "lark": (
        "lark_mcp_server_url",
        "lark_mcp_transport",
        "lark_mcp_tool_capabilities",
    ),
    "hotel": (
        "hotel_mcp_server_url",
        "hotel_mcp_transport",
        "hotel_mcp_tool_capabilities",
    ),
}


def _server_config(server: str) -> tuple[str, str, str]:
    """(url, transport, capabilities JSON) for one named server."""
    url_field, transport_field, map_field = _MCP_SERVERS[server]
    return (
        getattr(settings, url_field),
        getattr(settings, transport_field),
        getattr(settings, map_field),
    )


def _capability_map(server: str) -> dict[str, _ToolMapping]:
    """Parse one server's ``<NAME>_MCP_TOOL_CAPABILITIES`` map into
    {tool_name: _ToolMapping}.

    Each value is a capability string (old form) or an object with a
    "capability" plus optional registry metadata (see
    ``_parse_mapping_value``). A malformed per-tool value denies that
    tool only; malformed JSON or a non-dict top level denies
    everything (fail-closed, as before).
    """
    _, _, raw = _server_config(server)
    map_field = _MCP_SERVERS[server][2].upper()
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning("%s is not valid JSON; denying all MCP tools", map_field)
        return {}
    if not isinstance(parsed, dict):
        logger.warning("%s must be a JSON object; denying all MCP tools", map_field)
        return {}
    mapping: dict[str, _ToolMapping] = {}
    for name, value in parsed.items():
        entry = _parse_mapping_value(str(name), value)
        if entry is not None:
            mapping[str(name)] = entry
    return mapping


def mission_uses_mcp_tools(capabilities: list[str] | None) -> bool:
    """True when any of the mission's capabilities is backed by an MCP
    tool mapping on ANY server (capabilities of ``_capability_map()``
    across servers). The deep-agent node gates ``load_mcp_tools()`` on
    this, so missions that never use MCP (e.g. agent_lark_me) skip the
    round-trip to the MCP servers entirely — no warning when a server
    is down, no tools to filter out later.
    """
    if not capabilities:
        return False
    mapped = {
        m.capability
        for server in _MCP_SERVERS
        for m in _capability_map(server).values()
    }
    return bool(set(capabilities) & mapped)


async def aload_mcp_tools(server: str) -> list:
    """Load tools from one named MCP server (async)."""
    url, transport, _ = _server_config(server)
    if not url:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({"default": {"url": url, "transport": transport}})
    tools = await client.get_tools()
    logger.info("Loaded %d MCP tools from %s (%s server)", len(tools), url, server)
    return tools


def load_mcp_tools(capabilities: list[str] | None = None) -> list:
    """Load MCP tools and register the mapped ones in the registry.

    Loads only the servers whose capability map intersects
    ``capabilities`` (when given); with no capabilities given it loads
    every configured server. Returns the tools that were registered.
    Tools with no capability mapping are skipped (default deny) with a
    warning — they are never handed to an agent. The caller must then
    use ``registry.get_langchain_tools(context)`` so the registry
    permission check decides which of them a mission may actually use.
    """
    registered = []
    for server in _MCP_SERVERS:
        url, _, _ = _server_config(server)
        if not url:
            continue
        mapping = _capability_map(server)
        if capabilities is not None and not (
            {m.capability for m in mapping.values()} & set(capabilities)
        ):
            continue
        try:
            tools = asyncio.run(aload_mcp_tools(server))
        except Exception as exc:  # noqa: BLE001 — MCP is best-effort
            logger.warning("Could not load MCP tools from %s: %s", url, exc)
            continue
        map_field = _MCP_SERVERS[server][2].upper()
        for tool in tools:
            entry = mapping.get(tool.name)
            if entry is None:
                logger.warning(
                    "Denying MCP tool %s: no capability mapping in "
                    "%s (default deny)",
                    tool.name,
                    map_field,
                )
                continue
            sync_tool = _as_sync_tool(tool, entry.rename)
            registry.register(
                sync_tool, capability=entry.capability, permission="mcp",
                timeout_seconds=entry.timeout_seconds,
                read_only=entry.read_only,
                requires_approval=entry.requires_approval,
                destructive_target_args=entry.destructive_target_args,
            )
            registered.append(sync_tool)
    if registered:
        # The registry gained tools after startup: the skill loader's
        # cached tool set is stale — drop it so the next load_skills()
        # re-reads the registry and skill maps keep their MCP tools
        # (otherwise the reception plan trace stays empty).
        try:
            from runtime.skills.loader import reset_known_tools_cache

            reset_known_tools_cache()
        except Exception:  # noqa: BLE001 — validation is best-effort
            logger.debug("Could not reset the skill tool cache")
    return registered
