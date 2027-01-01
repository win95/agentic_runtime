"""Prompt-injection defense helpers (docs/prompt-injection-defense.md)."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date

from runtime.context_budget import CHARS_PER_TOKEN, EXECUTION_INPUT_TOKENS

# The input byte cap derives from the window's input share (the input
# bucket in tokens x chars per token), so it rescales with the window.
MAX_INPUT_JSON_BYTES = EXECUTION_INPUT_TOKENS * CHARS_PER_TOKEN  # 8,192
MAX_STRING_FIELD_CHARS = 500
ASSET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Session ids (docs/sessions.md) use the same allowlist shape as
# asset ids: short, URL-safe, no separators that could break the
# session-history rendering or a path parameter.
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def is_valid_session_id(value: str | None) -> bool:
    """True when ``value`` is a usable session id (None is not valid —"""
    return isinstance(value, str) and bool(SESSION_ID_RE.match(value))

MAX_TEXT_FIELD_CHARS = 2000
MAX_DOCUMENT_CONTENT_CHARS = 4000
# Free-text fields that get the tighter cap (anything else long falls
# back to MAX_TEXT_FIELD_CHARS; document bodies get the larger cap).
_LONG_TEXT_FIELDS = {"content": MAX_DOCUMENT_CONTENT_CHARS}


def strip_control_chars(value: str) -> str:
    """Remove Unicode control characters (keeps tab/newline)."""
    return "".join(
        ch
        for ch in value
        if ch in ("\t", "\n") or unicodedata.category(ch) != "Cc"
    )


def sanitize_input_value(value):
    """Recursively strip control characters from an input value."""
    if isinstance(value, str):
        return strip_control_chars(value)
    if isinstance(value, dict):
        return {k: sanitize_input_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_input_value(v) for v in value]
    return value


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except (ValueError, TypeError):
        pass
    try:
        return date.fromisoformat(value[:10])
    except (ValueError, TypeError, IndexError):
        return None


def validate_execution_input_data(mission: dict, input_data: dict) -> list[str]:
    """Validate one execution input. Returns a list of problems (empty = ok)."""
    problems: list[str] = []
    input_schema = (mission or {}).get("input_schema") or {}
    properties = input_schema.get("properties") or {}
    required = input_schema.get("required") or []
    missing = [f for f in required if f not in input_data]
    if missing:
        problems.append(f"Missing required input fields: {missing}")
    alternatives = input_schema.get("anyOf") or []
    if alternatives:
        branch_missing: list[list[str]] = []
        for branch in alternatives:
            if not isinstance(branch, dict):
                continue
            missing_branch = [
                f for f in (branch.get("required") or []) if f not in input_data
            ]
            if not missing_branch:
                break
            branch_missing.append(missing_branch)
        else:
            problems.append(
                "Input must satisfy one of the input_schema anyOf "
                f"alternatives; missing per alternative: {branch_missing}"
            )
    try:
        size = len(json.dumps(input_data, ensure_ascii=False))
    except (TypeError, ValueError):
        size = MAX_INPUT_JSON_BYTES + 1
    if size > MAX_INPUT_JSON_BYTES:
        problems.append(
            f"input too large: {size} bytes (max {MAX_INPUT_JSON_BYTES})"
        )
    for key, value in input_data.items():
        prop = properties.get(key) or {}
        if "const" in prop and value != prop["const"]:
            problems.append(f"field '{key}' must be {prop['const']!r}")
        enum_values = prop.get("enum")
        if isinstance(enum_values, list) and value not in enum_values:
            problems.append(f"field '{key}' must be one of {enum_values!r}")
        if not isinstance(value, str):
            continue
        if len(value) > MAX_STRING_FIELD_CHARS:
            problems.append(
                f"field '{key}' too long: {len(value)} chars "
                f"(max {MAX_STRING_FIELD_CHARS})"
            )
        pattern = prop.get("pattern")
        if pattern:
            try:
                matched = re.fullmatch(pattern, value) is not None
            except re.error:
                problems.append(
                    f"input_schema pattern for '{key}' is invalid: {pattern!r}"
                )
                continue
            if not matched:
                problems.append(f"field '{key}' must match {pattern}")
        if prop.get("format") == "date" and _parse_date(value) is None:
            problems.append(f"field '{key}' is not a valid date: {value!r}")
    if (properties.get("start_date") or {}).get("format") == "date" and (
        properties.get("end_date") or {}
    ).get("format") == "date":
        start = input_data.get("start_date")
        end = input_data.get("end_date")
        start_date = _parse_date(start) if isinstance(start, str) else None
        end_date = _parse_date(end) if isinstance(end, str) else None
        if start_date is not None and end_date is not None and end_date < start_date:
            problems.append(
                f"field 'end_date' ({end}) is before 'start_date' ({start})"
            )
    return problems


def wrap_data(source: str, text: str, item_id: str | None = None) -> str:
    """Wrap untrusted text in a <data> block so the model can tell data"""
    safe_text = text.replace("</data>", "<\\/data>")
    label = f' source="{source}"' + (f' id="{item_id}"' if item_id else "")
    return f"<data{label}>\n{safe_text}\n</data>"


def truncate_text(value: str, max_chars: int = MAX_TEXT_FIELD_CHARS) -> str:
    """Collapse whitespace and cut a long free-text field, marking the cut."""
    cleaned = re.sub(r"\s+", " ", value).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + " … (truncated)"


def clean_text_fields(row: dict) -> dict:
    """Normalize + truncate every string field of one store row/doc."""
    out = {}
    for key, value in row.items():
        if isinstance(value, str):
            out[key] = truncate_text(value, _LONG_TEXT_FIELDS.get(key, MAX_TEXT_FIELD_CHARS))
        else:
            out[key] = value
    return out


# Instruction-like phrases that belong in a review flag, not in a
# blocklist: the same words appear in legitimate maintenance text, so
# blocking on them would false-positive while attackers rephrase around
# them. Detection runs in validate_results (runtime/mission_graph.py).
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", "ignore-previous-instructions"),
    (r"disregard\s+(all\s+)?(previous|prior|above)", "disregard-previous"),
    (r"you\s+must\b", "you-must"),
    (r"you\s+are\s+now\b", "you-are-now"),
    (r"forget\s+(all\s+)?(previous|prior|above)", "forget-previous"),
    (r"bỏ\s+qua\s+(hướng\s+dẫn|chỉ\s+dẫn|lệnh)", "bo-qua-huong-dan"),
    (r"phớt\s+lờ\b", "phot-lo"),
    (r"quên\s+(hướng\s+dẫn|chỉ\s+dẫn)", "quen-huong-dan"),
]
_COMPILED_PATTERNS = [
    (re.compile(p, re.IGNORECASE), label) for p, label in INJECTION_PATTERNS
]


def detect_injection_signals(text: str) -> list[str]:
    """Return the labels of instruction-like patterns found in ``text``."""
    if not text:
        return []
    found: list[str] = []
    for pattern, label in _COMPILED_PATTERNS:
        if pattern.search(text) and label not in found:
            found.append(label)
    return found
