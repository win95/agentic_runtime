"""Context window budget — default 256,000-token window (Gemma 4 26B A4B),
configurable via MAX_CONTEXT_TOKENS (``app/config.py``,
``Settings.max_context_tokens``). The token numbers in the table below
are the DEFAULT-window values; every share row rescales with the window.

One source of truth for how the window is split (approved 2026-11-10;
revised 2026-11-15: retrieval and skills up, history down, plus a
long-term-memory block carved out of history; halved 2026-11-27 to
fit the qwen3-8b window; raised 2026-12-03 to the 256,000-token window
of ``@cf/google/gemma-4-26b-a4b-it`` — Workers AI catalog).

Two kinds of budget live here:

* **Window shares** (system prompt, tool definitions, skills,
  retrieval, history, live turns, tool results, total trim, KV
  reserve) — exact fractions of ``MAX_CONTEXT_TOKENS``. Changing the
  window rescales them.
* **Fixed caps** that deliberately do NOT follow the window, because a
  bigger window must not make them cost more or weaken a limit:

  - ``OUTPUT_RESERVE_TOKENS`` = 8,192 — the response ``max_tokens``
    (reasoning + the tool-call payload). 5/32 of 256k would be 40,000,
    which only raises the worst-case cost/latency of one runaway call
    ($0.30 per M output tokens, ~40 tokens/s). 8,192 leaves ~30x the
    ~260 reasoning tokens a simple tool-calling turn spends.
  - the fast-router caps ``ROUTER_PROMPT_TOKENS`` (1,024),
    ``ROUTER_HISTORY_TOKENS`` (307) and the flow route prompt
    ``ROUTE_INSTRUCTION_TOKENS`` (2,048): the router must stay small
    and fast (5s budget); a bigger window gives it nothing.
  - ``EXECUTION_INPUT_TOKENS`` (2,048 = the 8,192-byte input cap in
    ``runtime/security.py``): an abuse/injection limit, not a context
    share.
  - ``SESSION_HISTORY_TOKENS`` (2,048) and ``LTM_TOKENS`` (512): the
    prior-turn blocks injected into every prompt. Agents pin their
    own numbers (``session_history`` in the agent YAML); an
    unpinned default must not silently grow 16x.

========================  =========  ======
Component                 Tokens     Basis
========================  =========  ======
System prompt             8,000      1/32 share
Tool definitions          16,000     1/16 share
Skills                    16,000     1/16 share
Retrieved context         64,000     1/4 share
Execution input           2,048      fixed
Conversation + tool out   64,000     1/4 share
Output reserve            8,192      fixed
KV cache / agent          16,000     1/16 share
========================  =========  ======

(The table is the budget CAPS; a run only spends what its content
needs — a typical Lark turn is ~5-6k prompt tokens.)

Every share-based value derives from its share of
``MAX_CONTEXT_TOKENS`` (exact fractions), so changing the window
rescales those rows instead of leaving hardcoded numbers behind.

The history slice (64,000) is shared three ways: the session-history
block (``runtime/session_history.py``), the long-term-memory block
(``runtime/long_term_memory.py``), and the current run's own
conversation + tool output. The trim enforces the slice dynamically:
``HookMiddleware.before_model`` trims turns to ``HISTORY_TOKENS``
minus the history/LTM blocks actually rendered for the run
(``reserved_history_tokens``).

Enforcement (best-effort where noted, never crash a run):

- System prompt / tools / skills: measured at build time in
  ``deep_agent_node``; an overrun logs a warning and is noted on the
  execution — the run still proceeds.
- Retrieved context: ``retrieval_max_chars()`` derives the hook's char
  cap from RETRIEVAL_TOKENS (x 4 chars). The mission YAML may still
  override ``max_chars`` per mission.
- Execution input: capped upstream at ``MAX_INPUT_JSON_BYTES``
  (``EXECUTION_INPUT_TOKENS`` x 4 chars) = 8,192 bytes.
- History: ``HookMiddleware.before_model`` trims the oldest complete
  turns (AIMessage + its ToolMessages) until the turn total fits the
  effective history budget. A trimmed turn is NOT lost: it is encoded
  into long-term memory first (``runtime/long_term_memory.py``).
- Total window: the same hook also trims when the WHOLE prompt exceeds
  80% of the window (``TOTAL_TRIM_TOKENS`` = 204,800).
- Tool results: ``tool_budget.max_result_tokens`` defaults to the
  window-ratio share (``TOOL_RESULT_SHARE`` ≈ 36.6%, 93,750 tokens);
  a mission may override it in YAML, 0 disables the budget.
- Router caps are fixed (see above); skill maps and per-agent
  ``session_history`` accept window shares as strings in YAML
  (``"3/32"``, ``"0.30"``, ``"30%"`` — resolved by
  ``share_string_to_tokens`` AGAINST THE CONFIGURED WINDOW, so ``"1/4"`` is
  64,000 at the default 256,000); plain ints stay absolute token counts and are what
  seeds should use for anything that must not scale.
- Output reserve: passed as ``max_tokens`` when the chat model is
  built (``runtime/llm_factory.py``).
- KV cache: a standalone reserve per agent, never spent by trimming.

Token counting is an ESTIMATE (``ceil(chars / 4)``): the proxy serves
a custom model with no local tokenizer to count against (tiktoken is
disabled for the same reason in ``llm_factory``), so budgets are
enforced on the estimate. Vietnamese text tokenizes denser than
English, so the estimate is optimistic for Vietnamese tool output —
the trim loop re-checks before every model call, which bounds the
error to one turn.
"""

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
    """Window size (tokens) — the single root of every ratio budget.

    Resolved ONCE, at import time, so the module-level budget constants
    below (imported all over the runtime) scale without any caller
    changing how it imports this module.

    Mechanism (lazy Settings, in order):

    1. A FRESH ``app.config.Settings()`` — not the ``settings``
       singleton, which is built once at process start and would ignore
       a later env change (tests reload this module after monkeypatching
       the env). A fresh instance re-reads ``MAX_CONTEXT_TOKENS`` from
       the environment (``app/config.py``, ``Settings.max_context_tokens``,
       default 256,000), so the env var and Settings stay the one source
       of truth. The import is deferred inside this function:
       ``app/config.py`` imports nothing from ``runtime`` (only ``typing``
       + ``pydantic_settings``), so there is no import cycle — but keeping
       the import lazy also keeps this low-level module importable without
       pydantic_settings installed and without reading any ``.env`` file.
    2. If that fails for any reason (Settings unimportable /
       unconstructible — e.g. a non-integer env value failing pydantic
       validation, which also fails the module-level ``settings``
       singleton, so a full app import still fails fast), parse
       ``os.environ["MAX_CONTEXT_TOKENS"]`` directly.
    3. Anything else (unset, unparseable, <= 0) falls back to the
       default 256,000, so a bad value can never crash a run — this
       module's budgets are best-effort enforcement, never fatal.

    A new value only takes effect on process restart (or
    ``importlib.reload`` of this module in tests): the constants below
    are bound at import time, and existing ``from ... import X``
    bindings keep the value they were imported with.
    """
    try:
        from app.config import Settings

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
    """Resolve a share string to tokens of the window; None if unparseable.

    Accepted forms (all shares of ``MAX_CONTEXT_TOKENS``): ``"3/32"``
    (fraction), ``"0.30"`` (decimal), ``"30%"`` (percent). The share
    must be within 0..1 — anything else (unparseable, negative, above
    the window) returns None so callers can warn (skill maps) or raise
    (seed validation). Plain ints stay absolute token counts and never
    go through this helper.
    """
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


def effective_history_tokens(
    mission: dict | None,
    *,
    harness: MissionHarness | None = None,
) -> int:
    """History budget for one mission's run (tran 2026-11-19, harness opt-in).

    Default: ``HISTORY_TOKENS`` (64,000 at the 256,000 window) for every
    mission — same as before the per-mission history realloc.

    Opt-in: missions set ``harness.context_budget.reclaim_retrieval_for_history:
    true`` to move the unused retrieval slice (64,000 tok) into history
    instead (128,000 total history budget). Missions with
    ``execution.retrieval`` keep the default — their retrieval block consumes
    that slice at run time.

    ``harness`` is the run's already-resolved model when the caller
    has it (the mission graph resolves once per run); without one the
    harness is loaded (cached per mission).
    """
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


def retrieval_max_chars() -> int:
    """Char cap for the retrieval_context hook block, from its token budget."""
    return RETRIEVAL_TOKENS * CHARS_PER_TOKEN


def default_max_result_tokens() -> int:
    """Default tool-result budget for a run: the window-ratio share.

    Used when a mission does not set ``tool_budget.max_result_tokens``
    (None in the harness); an explicit YAML value overrides it and 0
    disables the budget.
    """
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
    """Group ai/tool messages into turns (ai + its following tools).

    System/human messages are not part of any turn. A tool message with
    no preceding ai message forms a singleton turn (defensive — should
    not happen in a well-formed history). Shared by ``trim_history``
    and the long-term-memory encoder, so a trimmed turn is stored as
    the same unit it was removed as.
    """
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
    """Drop whole lines from the start until ``text`` fits ``max_tokens``.

    Used when a fixed block (e.g. the flow catalog) must stay intact and
    a variable block (e.g. session history) yields. Preserves the most
    recent lines at the end of the text.
    """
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
    """Messages to remove so the turn total fits ``budget_tokens``.

    Removes the oldest complete turns first. System/human messages are
    never removed and are not counted (they have their own buckets).
    Returns [] when already within budget. The most recent turn is
    removed last, and only if every older turn is gone and the total
    is still over — per-tool output caps make that unreachable in
    practice.

    Returns message objects (not ids): langchain messages carry
    ``id=None`` until they enter the graph, so the caller maps them to
    ``RemoveMessage`` from the state, where ids exist.
    """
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
    """Overrun notes for the fixed prefix (system prompt / tools / skills).

    Returns one ``"<component> <used>/<budget> tokens (over)"`` string
    per overrun, [] when everything fits. Advisory only — the caller
    logs these and notes them on the execution; it never fails a run.
    """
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
