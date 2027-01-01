"""Write-tool preconditions: a write call's args must match the tool's schema."""

from __future__ import annotations

from runtime.tool_schema import schema_from_tool, validate_args_against_schema
from runtime.tools.registry import registry


def check_write_preconditions(tool_name: str, args: dict) -> str | None:
    """Return a refusal message, or None when the call may proceed."""
    entry = registry.get(tool_name)
    if entry is None or entry.read_only:
        return None
    schema = schema_from_tool(entry.tool) if entry.tool else entry.input_schema
    return validate_args_against_schema(tool_name, args or {}, schema) or None
