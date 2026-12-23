"""Cross-mission harness validation and deny-message template checks."""

from __future__ import annotations

import string
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.harness.schema import MissionHarness


def output_schema_declares_files(output_schema: dict | None) -> bool:
    """True when the mission output schema exposes a top-level ``files`` field."""
    if not isinstance(output_schema, dict):
        return False
    props = output_schema.get("properties")
    if not isinstance(props, dict):
        return False
    return "files" in props


def validate_output_artifacts_policy(
    harness: "MissionHarness",
    output_schema: dict | None,
    *,
    source: str = "mission",
) -> None:
    """``sink: minio`` requires ``output_schema.properties.files``."""
    if harness.output_artifacts.sink != "minio":
        return
    if output_schema_declares_files(output_schema):
        return
    raise ValueError(
        f"Invalid harness for {source}: output_artifacts.sink=minio requires "
        "output_schema.properties.files"
    )

_ALLOWED_DENY_FIELDS = frozenset({"tool_name"})


def validate_deny_message_template(template: str) -> None:
    """Only ``{tool_name}`` may appear — no format specs, attrs, or indices."""
    if not template.strip():
        raise ValueError("deny_message_template is empty")
    if "{{" in template or "}}" in template:
        raise ValueError("deny_message_template: escaped braces not allowed")
    if template.count("{") != 1 or template.count("}") != 1:
        raise ValueError("deny_message_template: must contain exactly {tool_name}")
    formatter = string.Formatter()
    try:
        for _literal, field_name, format_spec, conversion in formatter.parse(template):
            if field_name is None:
                continue
            base = field_name.split(".")[0].split("[")[0]
            if base not in _ALLOWED_DENY_FIELDS:
                raise ValueError(
                    f"deny_message_template: only {{tool_name}} allowed, got {{{field_name}}}"
                )
            if format_spec or conversion or field_name != base:
                raise ValueError(
                    "deny_message_template: format specs and field access not allowed"
                )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"deny_message_template: invalid: {exc}") from exc


def format_deny_message(template: str, tool_name: str) -> str:
    validate_deny_message_template(template)
    return template.replace("{tool_name}", tool_name)
