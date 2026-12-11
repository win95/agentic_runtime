"""Short choice replies ("1", "b") resolved against the bot's question.

A guest who answers the bot's numbered question with just "1" gave the
router nothing to route on: the message alone names no flow, so the
route model picked WAIT and the turn ended with no reply (exec
3a908058ef19, 2026-12-10). This module resolves such a reply
structurally — no keywords: the message must be a bare option label (a
number or a single letter, optionally followed by "." or ")"), and the
bot's previous reply in session history (the turn in the same thread
when the input names one, else the latest turn) must list that label
as an option line ("1. …", "2) …", "- a: …"). The resolved option rides
in the execution input as ``resolved_choice`` so the router and the
flow read what the guest chose.
"""

from __future__ import annotations

import re

_CHOICE_RE = re.compile(r"^\s*\(?([0-9]{1,2}|[A-Za-z])\s*[.):]?\s*$")
_OPTION_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?\(?([0-9]{1,2}|[A-Za-z])\s*[.):](?:\*\*)?\s+(\S.*)$"
)
_THREAD_FIELDS = ("root_id", "parent_id", "thread_id")
MAX_OPTION_CHARS = 400


def choice_label(message) -> str | None:
    """The option label when the message is only a label, else None."""
    if not isinstance(message, str):
        return None
    match = _CHOICE_RE.match(message)
    return match.group(1).lower() if match else None


def parse_options(text) -> dict[str, str]:
    """Option label -> option text, from the option lines of a reply."""
    options: dict[str, str] = {}
    if not isinstance(text, str):
        return options
    for line in text.splitlines():
        match = _OPTION_RE.match(line)
        if not match:
            continue
        label = match.group(1).lower()
        options.setdefault(label, match.group(2).strip()[:MAX_OPTION_CHARS])
    return options


def _question_turn(turns: list[dict], input_data: dict) -> dict | None:
    keys = {
        str(input_data[f])
        for f in _THREAD_FIELDS
        if isinstance(input_data.get(f), str) and input_data.get(f)
    }
    if keys:
        for turn in reversed(turns):
            if keys & set(turn.get("thread_keys") or []):
                return turn
    return turns[-1] if turns else None


def resolve_choice(input_data, session_history) -> dict | None:
    """{choice, option, question_execution_id} or None."""
    if not isinstance(input_data, dict):
        return None
    label = choice_label(input_data.get("message"))
    if label is None:
        return None
    turns = list((session_history or {}).get("turns") or [])
    turn = _question_turn(turns, input_data)
    if turn is None:
        return None
    options = parse_options(turn.get("summary"))
    if label not in options:
        return None
    return {
        "choice": label,
        "option": options[label],
        "question_execution_id": turn.get("execution_id"),
    }


def with_resolved_choice(input_data, session_history):
    """input_data plus ``resolved_choice`` when the reply resolves."""
    if not isinstance(input_data, dict) or "resolved_choice" in input_data:
        return input_data
    resolved = resolve_choice(input_data, session_history)
    if resolved is None:
        return input_data
    return {**input_data, "resolved_choice": resolved}


def route_choice_line(input_data) -> str | None:
    """The router's instruction line for a resolved choice reply."""
    resolved = (input_data or {}).get("resolved_choice") if isinstance(input_data, dict) else None
    if not isinstance(resolved, dict) or not resolved.get("option"):
        return None
    return (
        f"The guest's message is a short reply choosing option "
        f"{resolved.get('choice')} of the bot's previous question "
        f"(execution_input.resolved_choice): \"{resolved['option']}\". "
        "Route the flow that carries out that option — do not pick WAIT "
        "or END for it."
    )
