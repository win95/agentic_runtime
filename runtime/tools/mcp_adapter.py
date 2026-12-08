"""Generic MCP client adapter (Layer 5).

Loads tools from MCP servers configured ONLY by environment — one
URL/transport/capability map per server
(``<NAME>_MCP_SERVER_URL``, ``<NAME>_MCP_TRANSPORT``,
``<NAME>_MCP_TOOL_CAPABILITIES``; today ``lark``, ``hotel``, and
``rag``). No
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
``func``), but the sync callers of this runtime invoke the agent
synchronously (``run_deep_agent`` -> ``agent.invoke``; the async path
uses ``run_deep_agent_async`` -> ``agent.ainvoke`` since Phase B), so a
bare MCP tool raises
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
from datetime import datetime, timezone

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
    description travel with the rename. Results pass through
    ``_shape_result`` (P1 shim — restores the in-process result
    contract for the Lark READ tools).
    """
    tool_name = name or mcp_tool.name

    async def _coro(**kwargs):
        for arg in _STRIPPED_ARGS:
            kwargs.pop(arg, None)
        raw = await mcp_tool.ainvoke(kwargs)
        if tool_name in _SHAPED_TOOLS:
            raw = _decode_mcp_result(raw)
        return _shape_result(tool_name, raw)

    def _sync(**kwargs):
        return _run_sync(_coro(**kwargs))

    return StructuredTool.from_function(
        func=_sync,
        coroutine=_coro,
        name=tool_name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.args_schema,
    )


# Arguments the official Lark server advertises but this runtime never
# forwards: ``useUAT`` asks the server to act with a user access token.
# The bot works with groups and the organization, so it always acts as
# the app (tenant identity) — an LLM-supplied flag must not switch that.
_STRIPPED_ARGS = ("useUAT",)

# Tools whose results go through the P1 shim (our registry names).
_SHAPED_TOOLS = frozenset(
    {
        "lark_list_tasklists",
        "lark_list_tasklist_tasks",
        "lark_get_task",
        "lark_get_history",
        "lark_get_group",
    }
)


def _decode_mcp_result(raw):
    """Decode an MCP tool result into the JSON object it carries.

    ``langchain-mcp-adapters`` hands a tool call back as MCP content:
    a list of ``{"type": "text", "text": "<json>"}`` blocks (or a plain
    string). The official Lark server puts the API response as JSON in
    that text. Return the parsed dict so the shim and the agent's scope
    guards see a mapping; anything that is not a JSON object is returned
    unchanged. A non-zero Lark ``code`` without an ``error`` key gets
    one, so callers can tell failure from an empty result.
    """
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    texts = None
    if isinstance(raw, str):
        texts = [raw]
    elif (
        isinstance(raw, list)
        and raw
        and all(
            isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            for b in raw
        )
    ):
        texts = [b["text"] for b in raw]
    if texts is None:
        return raw
    try:
        parsed = json.loads("".join(texts))
    except (json.JSONDecodeError, ValueError):
        return raw
    if not isinstance(parsed, dict):
        return raw
    code = parsed.get("code")
    if isinstance(code, int) and not isinstance(code, bool) and code != 0 and "error" not in parsed:
        parsed["error"] = f"lark code {code}: {parsed.get('msg', '')}".strip()
    return parsed


# --- P1 result shim (Lark READ tools) -------------------------------------
# The official MCP server returns raw Lark API results, but the skill
# flows were written against the in-process tools' contract
# (runtime/integrations/lark_client.py). The shim restores the parts of
# that contract that are cheap and shape-tolerant. Everything here only
# ADDS keys, never removes or overwrites, and only runs on dict results
# without an "error" key. A shim failure never breaks the call: it logs
# and returns the raw result.
#
# What the shim does NOT do (open gaps — see services/mcp_tools/README.md):
# one page per call (the agent must page with page_token itself), and
# task/message shapes stay raw apart from the keys added here.

# Mirrors runtime/integrations/lark_client.py TASK_EMPTY_VISIBILITY_NOTE
# (kept as a local copy so the generic adapter does not import the Lark
# client): shown when a task list response has zero items — the Task API
# uses the app's tenant identity and only returns tasklists shared with
# the app and tasks the app created.
_TASK_EMPTY_VISIBILITY_NOTE = (
    "The bot uses the Lark app's tenant identity (tenant_access_token). "
    "It only sees tasklists that include the app as a member or viewer "
    "(share the tasklist with the bot in Lark Tasks) and tasks the app "
    "created. An empty list usually means missing access, not that Lark "
    "has no tasks for the user."
)

_SHIM_TOKEN_BUDGET = 4000  # same budget as the in-process lark_get_history (D-LARK-20)


def _shim_list_payload(result: dict, keys: tuple[str, ...]) -> list | None:
    """The list inside a result dict, any raw shape.

    Looks at the top level, then one level of "data" nesting, for a
    list under any of ``keys``. The keys are per tool: a tasklist list
    is searched under "tasklists"/"items" — never "tasks", so the
    tasklists are not aliased to a task list the skill would read as
    tasks.
    """
    containers = [result]
    data = result.get("data")
    if isinstance(data, dict):
        containers.append(data)
    for container in containers:
        for key in keys:
            value = container.get(key)
            if isinstance(value, list):
                return value
    return None


def _set_list_contract(result: dict, items: list, alias: str) -> None:
    """Add count/truncated/visibility_note for one list result.

    ``alias`` is the tool's own list key ("tasks" or "tasklists");
    set only when the result does not already carry it.
    """
    if alias not in result:
        result[alias] = items
    if "count" not in result:
        result["count"] = len(items)
    if "truncated" not in result:
        has_more = bool(result.get("has_more") or result.get("page_token"))
        data = result.get("data")
        if isinstance(data, dict):
            has_more = has_more or bool(data.get("has_more") or data.get("page_token"))
        result["truncated"] = has_more
    if len(items) == 0 and "visibility_note" not in result:
        result["visibility_note"] = _TASK_EMPTY_VISIBILITY_NOTE


def _normalize_task_due(task: dict) -> None:
    """Add ISO due + due_ms to one raw task dict (in place, additive only).

    The raw API returns due as {"timestamp": "<ms>", "is_all_day": bool}
    (or a bare ms number); the skill contract is due (ISO string) +
    due_ms (int ms). Keys already present are left alone; a due that is
    already a string is left alone.
    """
    if not isinstance(task, dict) or "error" in task:
        return
    due = task.get("due")
    ts_ms = None
    is_all_day = None
    if isinstance(due, dict):
        raw_ts = due.get("timestamp")
        if isinstance(raw_ts, bool):
            raw_ts = None
        if isinstance(raw_ts, (int, float)):
            ts_ms = int(raw_ts)
        elif isinstance(raw_ts, str) and raw_ts.strip().lstrip("-").isdigit():
            ts_ms = int(raw_ts.strip())
        if isinstance(due.get("is_all_day"), bool):
            is_all_day = due["is_all_day"]
    elif isinstance(due, (int, float)) and not isinstance(due, bool):
        ts_ms = int(due)
    if ts_ms is None:
        return
    if "due_ms" not in task:
        task["due_ms"] = ts_ms
    if not isinstance(task.get("due"), str):
        task["due"] = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
    if is_all_day is not None and "due_is_all_day" not in task:
        task["due_is_all_day"] = is_all_day


def _message_text(msg: dict) -> str:
    """Best-effort text of one raw message, for the token budget."""
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    body = msg.get("body")
    if isinstance(body, dict):
        inner = body.get("content")
        if isinstance(inner, str):
            try:
                parsed = json.loads(inner)
            except (json.JSONDecodeError, ValueError):
                return inner
            if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                return parsed["text"]
            return inner
        if isinstance(inner, dict) and isinstance(inner.get("text"), str):
            return inner["text"]
    if isinstance(body, str):
        return body
    return ""


def _truncate_messages(messages: list[dict]) -> tuple[list[dict], bool]:
    """Keep the newest messages fitting ~4,000 tokens (oldest first)."""
    kept: list[dict] = []
    used = 0
    for msg in reversed(messages):
        cost = len(_message_text(msg)) // 4 + 10
        if kept and used + cost > _SHIM_TOKEN_BUDGET:
            break
        kept.append(msg)
        used += cost
    kept.reverse()
    return kept, len(kept) < len(messages)


def _shape_result(name: str, result) -> object:
    """Restore the in-process result contract for one MCP tool call.

    Additive only: adds tasks/count/truncated/visibility_note (task
    lists), due/due_ms (tasks), messages/count/truncated/note
    (history). Returns the result unchanged on any unexpected shape.
    """
    if not isinstance(result, dict) or "error" in result:
        return result
    try:
        if name == "lark_list_tasklists":
            items = _shim_list_payload(result, ("tasklists", "items"))
            if items is not None:
                _set_list_contract(result, items, "tasklists")
        elif name == "lark_list_tasklist_tasks":
            items = _shim_list_payload(result, ("tasks", "items"))
            if items is not None:
                _set_list_contract(result, items, "tasks")
                for task in items:
                    _normalize_task_due(task)
        elif name == "lark_get_task":
            task = None
            for key in ("task", "data"):
                value = result.get(key)
                if isinstance(value, dict):
                    task = value
                    break
            if task is None and ("guid" in result or "summary" in result):
                task = result
            if task is not None:
                _normalize_task_due(task)
        elif name == "lark_get_history":
            items = _shim_list_payload(result, ("messages", "items"))
            if items is not None:
                kept, dropped = _truncate_messages(items)
                if "messages" not in result:
                    result["messages"] = kept
                if "count" not in result:
                    result["count"] = len(kept)
                if "truncated" not in result:
                    result["truncated"] = bool(
                        dropped or result.get("has_more") or result.get("page_token")
                    )
                if dropped and "note" not in result:
                    result["note"] = (
                        "history truncated to fit the ~4000-token tool budget "
                        "(oldest messages dropped first)"
                    )
    except Exception:  # noqa: BLE001 — the shim must never break a call
        logger.warning("MCP result shim failed for %s; returning raw result", name)
    return result


# Servers this adapter knows, and the settings fields each one reads.
# The field names are explicit (no dynamic prefix building) so a typo
# fails loudly at import time instead of silently reading nothing.
# NOTE (PR #20 leftover): the "hotel" server is DEAD in production —
# the hotel agent was removed — but the entry stays for test/compat
# (tests/test_mcp_adapter_metadata.py + tests/conftest.py mock a hotel
# MCP server). A server with an empty URL is skipped at load time, so
# this entry is inert unless hotel_mcp_server_url is set — do not point
# it at a live server; remove it only together with those tests.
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
    "rag": (
        "rag_mcp_server_url",
        "rag_mcp_transport",
        "rag_mcp_tool_capabilities",
    ),
}


# Auth header per server: (header name, settings field holding the
# value). A server not listed here, or with an empty value, connects
# without auth headers (lark / hotel: unchanged).
_MCP_SERVER_AUTH: dict[str, tuple[str, str]] = {
    "rag": ("X-API-Key", "rag_service_api_key"),
}


def mcp_connection(server: str, url: str, transport: str) -> dict:
    """langchain-mcp-adapters connection dict for one named server,
    with its auth header when one is configured (never logged)."""
    connection: dict = {"url": url, "transport": transport}
    auth = _MCP_SERVER_AUTH.get(server)
    if auth is not None:
        header, field_name = auth
        value = (getattr(settings, field_name, "") or "").strip()
        if value:
            connection["headers"] = {header: value}
    return connection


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


# Names the live MCP servers are known to serve, as registered in
# our registry (the "as" rename when present, else the served name).
# Used ONLY as a seed-time fallback in
# seeds/load_missions.py::_validate_tool_budget_max_calls: when a
# server's capability map is unconfigured in .env, its tools are
# still legitimate max_calls keys — a missing env entry must not
# turn a real MCP cap into a seed failure. Keep in sync with
# LARK_MCP_TOOL_CAPABILITIES / RAG_MCP_TOOL_CAPABILITIES in
# .env.example. The dead "hotel" server is deliberately excluded
# (PR #20 removed the hotel agent; its map is test/compat only).
KNOWN_MCP_TOOL_NAMES = frozenset(
    {
        # Lark server (LARK_MCP_TOOL_CAPABILITIES, "as" names).
        "lark_list_tasklists",
        "lark_list_tasklist_tasks",
        "lark_get_task",
        "lark_get_group",
        "lark_get_history",
        "lark_list_base_tables",
        "lark_search_base_records",
        # RAG server (RAG_MCP_TOOL_CAPABILITIES).
        "search_worker_documents",
        "rag_hybrid_search",
        "rag_vector_search",
    }
)


def known_mcp_tool_names() -> set[str]:
    """Every MCP tool name a mission may legitimately cap.

    Union of the fallback list above and the names in the
    configured ``<NAME>_MCP_TOOL_CAPABILITIES`` maps (rename if
    present, else the served name) — so a tool added to a map
    validates even before this list is updated, and a tool in the
    list validates even when its map is unconfigured in .env.
    """
    names = set(KNOWN_MCP_TOOL_NAMES)
    for server in _MCP_SERVERS:
        for served_name, mapping in _capability_map(server).items():
            names.add(mapping.rename or served_name)
    return names


def mission_uses_mcp_tools(capabilities: list[str] | None) -> bool:
    """True when any of the mission's capabilities is backed by an MCP
    tool mapping on ANY server (capabilities of ``_capability_map()``
    across servers). The deep-agent node gates ``load_mcp_tools()`` on
    this, so a mission whose capabilities never intersect any MCP
    mapping skips the round-trip to the MCP servers entirely — no
    warning when a server is down, no tools to filter out later.
    """
    if not capabilities:
        return False
    mapped = {
        m.capability
        for server in _MCP_SERVERS
        for m in _capability_map(server).values()
    }
    return bool(set(capabilities) & mapped)


def effective_mcp_capabilities(mission: dict | None) -> list[str]:
    """Mission capabilities, plus the worker-only ``worker_rag``
    capability when the run needs the RAG MCP server even though no
    mission capability maps to it (option b — expand the gate).

    A mission needs the RAG MCP server when it declares a worker
    subagent (``execution.subagents`` — the worker is built with
    ``worker_rag`` as an extra capability so it can call
    ``search_worker_documents``) or a retrieval block whose sources
    include ``documents`` (``execution.retrieval`` — the run reads
    worker documents; a sources-less block counts too, since the
    default sources include documents). Neither is a mission-level
    ``capabilities`` entry, so the plain capability ∩ MCP-map gate
    would skip the rag server entirely — e.g. agent_lark_me declares
    only lark_* capabilities, so the rag server never loaded and the
    worker only ever saw the built-in direct-Qdrant
    ``search_worker_documents``, never the MCP-served one the rag
    service owns after the RAG extract.

    The union is LOAD-ONLY: the returned list is passed to the load
    gate and to ``load_mcp_tools_async`` so the server connects and
    registers its tools. It is NOT written back to the mission and
    NOT added to any agent context, so the registry permission check
    still decides per agent — the parent never gains ``worker_rag``
    (or ``documents``), and the worker gains them only through its
    own extra capabilities at build time. A mission with neither
    subagents nor a documents retrieval gets its bare capabilities
    back, and the rag server stays skipped exactly as before.
    """
    caps = list(((mission or {}).get("capabilities") or []))
    execution = (mission or {}).get("execution") or {}
    subs = execution.get("subagents") or []
    if isinstance(subs, list):
        has_subagent = any(
            (s.get("agent_id") if isinstance(s, dict) else s) for s in subs
        )
    else:
        has_subagent = bool(subs)
    retrieval = execution.get("retrieval") or {}
    has_documents_retrieval = False
    if isinstance(retrieval, dict) and retrieval:
        sources = retrieval.get("sources")
        has_documents_retrieval = sources is None or (
            isinstance(sources, list) and "documents" in sources
        )
    if (has_subagent or has_documents_retrieval) and "worker_rag" not in caps:
        caps.append("worker_rag")
    return caps


async def aload_mcp_tools(server: str) -> list:
    """Load tools from one named MCP server (async)."""
    url, transport, _ = _server_config(server)
    if not url:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({"default": mcp_connection(server, url, transport)})
    tools = await client.get_tools()
    logger.info("Loaded %d MCP tools from %s (%s server)", len(tools), url, server)
    return tools


def _register_server_tools(server: str, tools: list, mapping: dict[str, _ToolMapping]):
    """Register one server's tools in the registry (default deny for
    unmapped names). Shared by :func:`load_mcp_tools` (sync) and
    :func:`load_mcp_tools_async` so the two paths cannot drift apart.

    Returns ``(registered, registered_names, denied_names)``.
    """
    map_field = _MCP_SERVERS[server][2].upper()
    registered = []
    registered_names: list[str] = []
    denied_names: list[str] = []
    for tool in tools:
        entry = mapping.get(tool.name)
        if entry is None:
            logger.warning(
                "Denying MCP tool %s: no capability mapping in "
                "%s (default deny)",
                tool.name,
                map_field,
            )
            denied_names.append(tool.name)
            continue
        sync_tool = _as_sync_tool(tool, entry.rename)
        registry.register(
            sync_tool, capability=entry.capability, permission="mcp",
            timeout_seconds=entry.timeout_seconds,
            read_only=entry.read_only,
            requires_approval=entry.requires_approval,
            destructive_target_args=entry.destructive_target_args,
            origin=f"mcp:{server}",
        )
        registered.append(sync_tool)
        registered_names.append(sync_tool.name)
    return registered, registered_names, denied_names


def _log_mcp_inventory(server: str, url: str, tools: list,
                       registered_names: list[str], denied_names: list[str]) -> None:
    """One inventory line per server load (loud by design: the YAML
    never lists MCP tools, so this line is the only place a missing
    mapping surfaces)."""
    map_field = _MCP_SERVERS[server][2].upper()
    if denied_names:
        logger.warning(
            "MCP inventory %s (%s): %d served, %d registered %s, "
            "%d denied (no capability mapping in %s): %s",
            server, url, len(tools), len(registered_names),
            registered_names, len(denied_names), map_field,
            denied_names,
        )
    else:
        logger.info(
            "MCP inventory %s (%s): %d served, %d registered %s, "
            "0 denied",
            server, url, len(tools), len(registered_names),
            registered_names,
        )


def _reset_skill_tool_cache() -> None:
    """Drop the skill loader's cached tool set after the registry
    gained tools (see :func:`load_mcp_tools`)."""
    try:
        from runtime.skills.loader import reset_known_tools_cache

        reset_known_tools_cache()
    except Exception:  # noqa: BLE001 — validation is best-effort
        logger.debug("Could not reset the skill tool cache")


async def load_mcp_tools_async(capabilities: list[str] | None = None) -> list:
    """Async twin of :func:`load_mcp_tools` — same servers, same
    capability filter, same registration, but the per-server load is
    ``await aload_mcp_tools(server)`` instead of ``asyncio.run(...)``.

    The sync ``load_mcp_tools`` cannot run inside the async mission
    graph: ``asyncio.run`` raises inside a running event loop, and
    the ``except`` in the sync version would swallow it and silently
    run the mission with no MCP tools. The async deep-agent node
    calls this instead.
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
            tools = await aload_mcp_tools(server)
        except Exception as exc:  # noqa: BLE001 — MCP is best-effort
            logger.warning("Could not load MCP tools from %s: %s", url, exc)
            continue
        server_registered, registered_names, denied_names = _register_server_tools(
            server, tools, mapping
        )
        registered.extend(server_registered)
        _log_mcp_inventory(server, url, tools, registered_names, denied_names)
    if registered:
        _reset_skill_tool_cache()
    return registered


def load_mcp_tools(capabilities: list[str] | None = None) -> list:
    """Load MCP tools and register the mapped ones in the registry.

    Loads only the servers whose capability map intersects
    ``capabilities`` (when given); with no capabilities given it loads
    every configured server. Returns the tools that were registered.
    Tools with no capability mapping are skipped (default deny) with a
    warning — they are never handed to an agent — and every server
    load logs one inventory line (served / registered / denied names),
    so a missing mapping surfaces here instead of later as a missing
    tool at runtime. The caller must then use
    ``registry.get_langchain_tools(context)`` so the registry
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
        server_registered, registered_names, denied_names = _register_server_tools(
            server, tools, mapping
        )
        registered.extend(server_registered)
        _log_mcp_inventory(server, url, tools, registered_names, denied_names)
    if registered:
        # The registry gained tools after startup: the skill loader's
        # cached tool set is stale — drop it so the next load_skills()
        # re-reads the registry and skill maps keep their MCP tools
        # (otherwise the reception plan trace stays empty).
        _reset_skill_tool_cache()
    return registered
