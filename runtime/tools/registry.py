"""Tool Registry — candidates for agents, with runtime permission checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ToolEntry:
    name: str
    description: str
    capability: str
    permission: str = ""
    # Layer 4 (prompt-injection defense): a tool that writes, deletes or
    # dispatches is read_only=False. Default True — least privilege.
    # Write tools are only visible to missions whose capability matches,
    # and a human-in-the-loop confirmation step is required before a
    # write tool may run unsupervised — the ``request_permission`` hook
    # (``runtime/hooks/builtin.py``) enforces it on PreToolUse (see
    # docs/prompt-injection-defense.md).
    read_only: bool = True
    # Origin — who serves this tool, and therefore which config
    # governs it. "builtin" = a self-written function-calling tool
    # (in-process, registered on import); the mission/agent YAML
    # (allowed_tools) manages exactly these. "mcp:<server>" = a tool
    # served by an MCP server; the YAML never lists it — the server's
    # <NAME>_MCP_TOOL_CAPABILITIES map governs it (capability,
    # read_only, timeout, requires_approval), and the mission's
    # capabilities gate it. See check() below.
    origin: str = "builtin"
    implementation: str = ""
    timeout_seconds: int = 60
    retry_count: int = 1
    input_schema: dict = field(default_factory=dict)
    tool: object | None = None  # the langchain @tool object
    # Layer 4 (prompt-injection defense): argument names holding the
    # id of the thing a destructive call targets (e.g. a delete tool
    # targets ``mission_id``). The guard hook denies the call when the
    # named id does not appear in the execution input — declared here
    # at register time, not in a module-level map in the hook.
    destructive_target_args: tuple[str, ...] = ()
    # Layer 2 (human approval): whether a destructive call needs a
    # human approval before it runs. Default True — fail-closed.
    # Opt out (False) only when no approver can ever reach the
    # approval path and the guard + agent scope already authorize
    # the call.
    requires_approval: bool = True


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolEntry] = {}

    def register(self, tool, capability: str, permission: str = "",
                 timeout_seconds: int = 60, retry_count: int = 1,
                 read_only: bool = True,
                 destructive_target_args: tuple[str, ...] | str | None = None,
                 requires_approval: bool = True,
                 origin: str = "builtin") -> ToolEntry:
        """Register a langchain @tool under a business capability."""
        if isinstance(destructive_target_args, str):
            destructive_target_args = (destructive_target_args,)
        if origin == "builtin":
            # tool.__module__ is langchain's StructuredTool module; the
            # code that runs lives in the wrapped function's module.
            fn = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
            implementation = f"{getattr(fn, '__module__', tool.__module__)}.{tool.name}"
        else:
            implementation = f"{origin}:{tool.name}"
        entry = ToolEntry(
            name=tool.name,
            description=tool.description or "",
            capability=capability,
            permission=permission,
            read_only=read_only,
            origin=origin,
            implementation=implementation,
            timeout_seconds=timeout_seconds,
            retry_count=retry_count,
            input_schema=dict(getattr(tool, "args", {}) or {}),
            tool=tool,
            destructive_target_args=tuple(destructive_target_args or ()),
            requires_approval=requires_approval,
        )
        self._tools[entry.name] = entry
        logger.debug("Registered tool %s (capability=%s)", entry.name, capability)
        return entry

    def get(self, name: str) -> ToolEntry | None:
        return self._tools.get(name)

    def is_mcp_tool(self, name: str) -> bool:
        """True when the named tool is registered from an MCP server."""
        entry = self._tools.get(name)
        return entry is not None and entry.origin.startswith("mcp")

    def list(self) -> list[ToolEntry]:
        return sorted(self._tools.values(), key=lambda e: e.name)

    def check(self, tool_name: str, context: dict) -> bool:
        """Runtime permission check for one tool in one execution context."""
        entry = self._tools.get(tool_name)
        if entry is None:
            return False
        capabilities = context.get("capabilities")
        if capabilities is not None and entry.capability not in capabilities:
            return False
        allowed_tools = context.get("allowed_tools")
        if (
            allowed_tools is not None
            and entry.origin == "builtin"
            and not entry.read_only
            and tool_name not in allowed_tools
        ):
            return False
        permissions = context.get("permissions") or []
        if permissions and entry.permission and entry.permission not in permissions:
            return False
        return True

    def list_for_context(self, context: dict) -> list[ToolEntry]:
        return [e for e in self.list() if self.check(e.name, context)]

    def get_langchain_tools(self, context: dict) -> list:
        """Langchain tool objects the agent may actually call in this context."""
        scope_asset = (context.get("input") or {}).get("asset_id")
        allow_cross = bool(
            (context.get("execution_config") or {}).get("allow_cross_asset")
        )
        session_id = str(context.get("session_id") or "")
        mission_id = str(context.get("mission_id") or "")
        agent = context.get("agent")
        tools = []
        for entry in self.list_for_context(context):
            if entry.tool is None:
                continue
            tool = entry.tool
            if scope_asset and not allow_cross and _takes_asset_id(tool):
                tool = _scoped_tool(tool, str(scope_asset))
            if session_id and agent is not None:
                tool = agent.scope_tool(tool, session_id, mission_id)
            tools.append(tool)
        return tools


def _takes_asset_id(tool) -> bool:
    """True when the langchain tool accepts an ``asset_id`` argument."""
    schema = getattr(tool, "args_schema", None)
    if schema is not None:
        try:
            return "asset_id" in (schema.model_fields or {})
        except Exception:  # noqa: BLE001 — fall through to the args dict
            pass
    return "asset_id" in (getattr(tool, "args", None) or {})


def _scoped_tool(tool, scope_asset_id: str):
    """Copy a langchain tool, refusing calls for another ``asset_id``."""
    def _refusal(requested):
        return {
            "error": (
                f"asset_id '{requested}' is outside this execution's "
                f"scope (asset_id '{scope_asset_id}'); refused"
            ),
            "asset_id": requested,
            "stub": False,
        }

    def _guarded(**kwargs):
        requested = kwargs.get("asset_id")
        if requested is not None and str(requested) != scope_asset_id:
            return _refusal(requested)
        return tool.invoke(kwargs)

    update: dict = {"func": _guarded}
    if getattr(tool, "coroutine", None) is not None:
        async def _aguarded(**kwargs):
            requested = kwargs.get("asset_id")
            if requested is not None and str(requested) != scope_asset_id:
                return _refusal(requested)
            return await tool.ainvoke(kwargs)

        update["coroutine"] = _aguarded
    return tool.model_copy(update=update)


# Global registry — tools register themselves on import (see fault_tools).
registry = ToolRegistry()
