"""Context window budget — default 256,000-token window (Gemma 4 26B A4B),"""

from __future__ import annotations

import json
import math
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.harness.schema import MissionHarness

from fractions import Fraction

# Default window (tokens) when MAX_CONTEXT_TOKENS is unset, unparseable
# or <= 0 — the previous hardcoded behaviour (256,000-token window of
# @cf/google/gemma-4-26b-a4b-it). The only literal 256,000 in this module.
_DEFAULT_MAX_CONTEXT_TOKENS = 256_000


def _resolve_max_context_tokens() -> int:
    """Window size (tokens) — the single root of every ratio budget."""
    try:
        from infra.config import Settings

        value = Settings().max_context_tokens
        if isinstance(value, int) and value > 0:
            return value
    except Exception:  # noqa: BLE001 — window must never break an import
        pass
    try:
        value = int(os.environ.get("MAX_CONTEXT_TOKENS", "").strip())
        if value > 0:
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    return _DEFAULT_MAX_CONTEXT_TOKENS


MAX_CONTEXT_TOKENS = _resolve_max_context_tokens()

# Shares of the window — the source of truth. Every component budget
# below derives from its share, so changing MAX_CONTEXT_TOKENS
# rescales every SHARE row (the fixed caps below do not follow it).
# Shares are exact fractions; at 256,000 each resolves to a whole
# number of tokens.
SYSTEM_PROMPT_SHARE = Fraction(1, 32)  # 3.125%
TOOL_DEFINITIONS_SHARE = Fraction(1, 16)  # 6.25%
SKILLS_SHARE = Fraction(1, 16)  # 6.25%
RETRIEVAL_SHARE = Fraction(1, 4)  # 25%
# EXECUTION_INPUT / ROUTE_INSTRUCTION / ROUTER_* / OUTPUT_RESERVE /
# SESSION_HISTORY / LTM are FIXED caps below, not window shares.
HISTORY_SHARE = Fraction(1, 4)  # 25%
# The session-history and long-term-memory blocks are carved out of
# the history slice, not added on top of it (their own caps are fixed
# at 2,048 / 512 — see below); the rest of the slice is the run's live
# turns (``LIVE_TURNS_SHARE``, the nominal budget for one run's own
# conversation + tool output).
LIVE_TURNS_SHARE = Fraction(3, 32)  # 9.375%
KV_CACHE_SHARE = Fraction(1, 16)  # 6.25%
# Tool results (tool_budget.max_result_tokens): the share of the window
# a run may spend on tool results before they are truncated/blocked.
# 375/1024 ≈ 36.6% — 93,750 tokens at a 256,000 window.
TOOL_RESULT_SHARE = Fraction(375, 1024)
# Total-window auto-trim: before_model trims the oldest turns whenever
# the whole prompt exceeds this share of the window (80% — 204,800
# tokens at 256,000).
TOTAL_TRIM_SHARE = Fraction(4, 5)
# Fast pre-worker router prompt (runtime/router/): the per-call prompt
# budget (catalog + instructions + history) is a FIXED 1,024 tokens —
# the router must stay small and fast whatever the window; history is
# ~30% of it (307 — sấp sỉ, +7 so với 300 cũ, tran 2026-12-01).
ROUTER_HISTORY_SHARE_OF_PROMPT = Fraction(3, 10)  # ~30%


def _share_tokens(share: Fraction) -> int:
    """Tokens for one share of the window (exact at power-of-two windows)."""
    return round(share * MAX_CONTEXT_TOKENS)


def share_string_to_tokens(text: str) -> int | None:
    """Resolve a share string to tokens of the window; None if unparseable."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    try:
        if s.endswith("%"):
            share = Fraction(s[:-1].strip()) / 100
        else:
            share = Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    if share < 0 or share > 1:
        return None
    return _share_tokens(share)


SYSTEM_PROMPT_TOKENS = _share_tokens(SYSTEM_PROMPT_SHARE)  # 8,000
TOOL_DEFINITIONS_TOKENS = _share_tokens(TOOL_DEFINITIONS_SHARE)  # 16,000
SKILLS_TOKENS = _share_tokens(SKILLS_SHARE)  # 16,000
RETRIEVAL_TOKENS = _share_tokens(RETRIEVAL_SHARE)  # 64,000
# Fixed caps (not window shares) — see the module docstring.
EXECUTION_INPUT_TOKENS = 2_048
HISTORY_TOKENS = _share_tokens(HISTORY_SHARE)  # 64,000
SESSION_HISTORY_TOKENS = 2_048
LTM_TOKENS = 512
LIVE_TURNS_TOKENS = _share_tokens(LIVE_TURNS_SHARE)  # 24,000
OUTPUT_RESERVE_TOKENS = 8_192
# Cap used when AGENT_LLM_THINKING_MODE=auto. Typical useful
# thoughts were 100-400 tokens (max successful-path ~490);
# the 864-1,110 token runaways were failed-reply retries.
# 2,048 leaves ~4x headroom for a long recap+tool call, and
# caps a worse runaway at ~50 s (40 tok/s) instead of the
# 8,192 reserve (~200 s, past the 120 s LLM timeout). 1,024
# would clip those retries mid-thought and risk a missing
# tool call (finish_reason=length).
AUTO_THINKING_MAX_TOKENS = 2_048
KV_CACHE_TOKENS_PER_AGENT = _share_tokens(KV_CACHE_SHARE)  # 16,000
TOTAL_TRIM_TOKENS = _share_tokens(TOTAL_TRIM_SHARE)  # 204,800
ROUTE_INSTRUCTION_TOKENS = 2_048
# Open todos shown to the flow route model (mission runtime): 1/8 of
# the route instruction, so the flow catalog keeps its share.
ROUTE_TODO_SHARE_OF_INSTRUCTION = 1 / 8
ROUTE_TODO_TOKENS = round(ROUTE_TODO_SHARE_OF_INSTRUCTION * ROUTE_INSTRUCTION_TOKENS)  # 256
ROUTER_PROMPT_TOKENS = 1_024
ROUTER_HISTORY_TOKENS = round(
    ROUTER_HISTORY_SHARE_OF_PROMPT * ROUTER_PROMPT_TOKENS
)  # 307

# Prompt side: everything except the output reserve and the KV cache
# reserve. 8,000 + 16,000 + 16,000 + 64,000 + 2,048 + 64,000 = 170,048.
PROMPT_SIDE_TOKENS = (
    SYSTEM_PROMPT_TOKENS
    + TOOL_DEFINITIONS_TOKENS
    + SKILLS_TOKENS
    + RETRIEVAL_TOKENS
    + EXECUTION_INPUT_TOKENS
    + HISTORY_TOKENS
)

COMPONENT_BUDGETS = {
    "system_prompt": SYSTEM_PROMPT_TOKENS,
    "tool_definitions": TOOL_DEFINITIONS_TOKENS,
    "skills": SKILLS_TOKENS,
    "retrieval": RETRIEVAL_TOKENS,
    "execution_input": EXECUTION_INPUT_TOKENS,
    "history": HISTORY_TOKENS,
    "output_reserve": OUTPUT_RESERVE_TOKENS,
    "kv_cache_per_agent": KV_CACHE_TOKENS_PER_AGENT,
}

CHARS_PER_TOKEN = 4

# Realistic token estimate (estimate_text_tokens) for the SESSION
# HISTORY budgets. Measured on 354 claude-haiku-5-5 LLM calls in MLflow
# (2026-12-10; Vietnamese prompts + JSON input + tool schemas): ~1.9
# chars/token overall, so ceil(chars / 4) under-counts by ~2x and a
# "1,536-token" history slice let ~3,000 real tokens through. A
# least-squares fit gave ~3.3 ASCII chars/token and ~2 tokens per
# non-ASCII char (Vietnamese diacritics, typographic punctuation).
# estimate_tokens keeps chars / 4: the router / route-instruction /
# tool-result budgets and their size guards are tuned in that unit
# (switching them needs a coordinated budget retune, see
# docs/history-context.md).
ASCII_CHARS_PER_TOKEN = 3.3
NON_ASCII_TOKENS_PER_CHAR = 2.0


def effective_history_tokens(
    mission: dict | None,
    *,
    harness: MissionHarness | None = None,
) -> int:
    """History budget for one mission's run (tran 2026-11-19, harness opt-in)."""
    from runtime.harness.registry import effective_harness

    mission_id = (mission or {}).get("mission_id")
    execution = (mission or {}).get("execution") or {}
    if harness is None:
        harness = effective_harness(mission_id, execution)
    reclaim = harness.context_budget.reclaim_retrieval_for_history
    if reclaim and not execution.get("retrieval"):
        return HISTORY_TOKENS + RETRIEVAL_TOKENS
    return HISTORY_TOKENS


def estimate_tokens(text) -> int:
    """Rough token count for budgeting: ceil(chars / 4). See module docstring."""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_text_tokens(text) -> int:
    """Realistic token estimate: ASCII chars / 3.3 + 2 per non-ASCII char."""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    if text.isascii():
        return math.ceil(len(text) / ASCII_CHARS_PER_TOKEN)
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return math.ceil(ascii_chars / ASCII_CHARS_PER_TOKEN + non_ascii * NON_ASCII_TOKENS_PER_CHAR)


def retrieval_max_chars() -> int:
    """Char cap for the retrieval_context hook block, from its token budget."""
    return RETRIEVAL_TOKENS * CHARS_PER_TOKEN


def default_max_result_tokens() -> int:
    """Default tool-result budget for a run: the window-ratio share."""
    return _share_tokens(TOOL_RESULT_SHARE)


def _message_text(message) -> str:
    """Content of a langchain message as plain text (duck-typed)."""
    content = getattr(message, "content", "") or ""
    if isinstance(content, str):
        text = content
    else:  # content blocks: join the text parts
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block)))
            else:
                parts.append(str(block))
        text = "\n".join(parts)
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        text += json.dumps(tool_calls, default=str)
    return text


def message_tokens(message) -> int:
    """Estimated tokens of one message (content + tool calls)."""
    return estimate_tokens(_message_text(message))


def group_turns(messages: list) -> list[list]:
    """Group ai/tool messages into turns (ai + its following tools)."""
    turns: list[list] = []
    for message in messages:
        mtype = getattr(message, "type", "")
        if mtype == "ai":
            turns.append([message])
        elif mtype == "tool":
            if turns and getattr(turns[-1][0], "type", "") == "ai":
                turns[-1].append(message)
            else:
                turns.append([message])
    return turns


def _turns(messages: list) -> list[list]:
    """Backwards-compatible alias for ``group_turns``."""
    return group_turns(messages)


def trim_text_to_token_budget(text: str, max_tokens: int) -> str:
    """Drop whole lines from the start until ``text`` fits ``max_tokens``."""
    if not text or max_tokens < 1:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    marker = "... (earlier session history omitted to fit route budget)"
    marker_tok = estimate_tokens(marker)
    lines = text.split("\n")
    original_count = len(lines)
    while (
        lines
        and estimate_tokens("\n".join(lines)) + marker_tok + (1 if lines else 0)
        > max_tokens
    ):
        lines.pop(0)
    if not lines:
        return (
            marker
            if marker_tok <= max_tokens
            else marker[: max(0, max_tokens * CHARS_PER_TOKEN)]
        )
    body = "\n".join(lines)
    if len(lines) < original_count:
        combined = f"{marker}\n{body}"
        if estimate_tokens(combined) <= max_tokens:
            return combined
        return trim_text_to_token_budget(body, max_tokens)
    return body


def trim_history(messages: list, budget_tokens: int = HISTORY_TOKENS) -> list:
    """Messages to remove so the turn total fits ``budget_tokens``."""
    turns = group_turns(messages)
    if not turns:
        return []
    totals = [sum(message_tokens(m) for m in turn) for turn in turns]
    total = sum(totals)
    remove: list = []
    idx = 0
    while total > budget_tokens and idx < len(turns):
        remove.extend(turns[idx])
        total -= totals[idx]
        idx += 1
    return remove


def check_prefix_budgets(
    system_prompt: str, tool_definitions: str, skills: str
) -> list[str]:
    """Overrun notes for the fixed prefix (system prompt / tools / skills)."""
    overruns = []
    for name, text, budget in (
        ("system_prompt", system_prompt, SYSTEM_PROMPT_TOKENS),
        ("tool_definitions", tool_definitions, TOOL_DEFINITIONS_TOKENS),
        ("skills", skills, SKILLS_TOKENS),
    ):
        used = estimate_tokens(text or "")
        if used > budget:
            overruns.append(f"{name} {used}/{budget} tokens (over)")
    return overruns
