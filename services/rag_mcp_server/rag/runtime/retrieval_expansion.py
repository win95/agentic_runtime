"""Phase 3 — gated query expansion + sub-question decomposition"""

from __future__ import annotations

import logging
import re

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.rag.runtime.retrieval_graph import gazetteer_seeds
from services.rag_mcp_server.rag.runtime.retrieval_weights import MULTI_PART_MIN_COUNT

logger = logging.getLogger(__name__)

# Ops values live in app/config.py; the names below are aliases so
# existing imports (runtime/retrieval_query_plan.py) keep working.
MAX_VARIANTS = settings.retrieval_max_variants
LOW_TOP1_VEC = settings.retrieval_low_top1_vec
SMALL_MARGIN_VEC = settings.retrieval_small_margin_vec

COMPARISON_RE = re.compile(
    r"\b(vs|versus|compare|compared|comparison|hotter|colder|higher|lower"
    r"|difference|differences)\b",
    re.IGNORECASE,
)
WH_RE = re.compile(r"\b(which|what|how|where|when|who|why)\b", re.IGNORECASE)
ASSET_CODE_RE = re.compile(r"\b(o\d{2})\b", re.IGNORECASE)
FAULT_CODE_RE = re.compile(r"\b(f-\d{3})\b", re.IGNORECASE)
ANY_CODE_RE = re.compile(
    r"\b(o\d{2}|f-\d{3}|motor-m\d|door-sensor-ds\d|controller-c\d"
    r"|brake-bk\d|building-b\d|doc-[a-z0-9-]+)\b",
    re.IGNORECASE,
)

EXPANSION_PROMPT = """You paraphrase a maintenance question so a search engine can find
the same answer with different words.

Rules:
- Paraphrase only. Do NOT add facts, asset names, codes, temperatures,
  or numbers that are not in the question.
- Keep each paraphrase a single question, about the same fault or document.
- Return exactly 3 paraphrases, one per line, with no numbering, no bullets, and no extra text.

Question: Elevator O21's traction motor M2 overheated (F-204). Which document covers the remedy?
Paraphrases:
What guide describes the fix for the overheated traction motor M2 on elevator O21 (F-204)?
Which manual covers the remedy when the traction motor M2 on O21 overheats (F-204)?
For elevator O21, where is the remedy documented for traction motor M2 overheating (F-204)?

Question: {question}
Paraphrases:"""

DECOMPOSITION_PROMPT = """You split a multi-part maintenance question into standalone
sub-questions, one per fact the question asks for.

Rules:
- Each sub-question must be answerable on its own. Copy asset names and codes exactly as written.
- Do NOT add facts, asset names, codes, or numbers that are not in the question.
- Return at most 3 sub-questions, one per line, with no numbering, no bullets, and no extra text.
- If the question has only one part, return it unchanged on a single line.

Question: O21's motor reached 92C (F-204) and O22's motor reached 88.5C (F-206).
Which had the hotter motor?
Sub-questions:
Which elevator had the hotter motor, O21 at 92C (F-204) or O22 at 88.5C (F-206)?
Which document covers motor overheating for O21 and O22?

Question: {question}
Sub-questions:"""



def has_exact_match(question: str) -> bool:
    """True when the question names at least one gazetteer code."""
    return bool(gazetteer_seeds(question))


def gating_decision(question: str, candidate_rows: list[dict]) -> dict:
    """Should this question be expanded? Deterministic gating rule."""
    scores = sorted(
        (float(r.get("vec_score", 0.0)) for r in candidate_rows), reverse=True
    )
    top1 = scores[0] if scores else 0.0
    top2 = scores[1] if len(scores) > 1 else 0.0
    margin = top1 - top2
    exact = has_exact_match(question)
    reasons: list[str] = []
    if top1 < LOW_TOP1_VEC:
        reasons.append("low_top1")
    if margin < SMALL_MARGIN_VEC:
        reasons.append("small_margin")
    if not exact:
        reasons.append("gazetteer_miss")
    return {
        "triggered": bool(reasons),
        "reasons": reasons,
        "top1_vec": round(top1, 4),
        "top2_vec": round(top2, 4),
        "margin_vec": round(margin, 4),
        "has_exact_match": exact,
    }



def detect_multi_part(question: str) -> dict:
    """Is this a multi-part question? Returns decision + reasons."""
    text = question or ""
    assets = {m.group(1).upper() for m in ASSET_CODE_RE.finditer(text)}
    faults = {m.group(0).upper() for m in FAULT_CODE_RE.finditer(text)}
    codes = {m.group(1).lower() for m in ANY_CODE_RE.finditer(text)}
    wh_words = {m.group(1).lower() for m in WH_RE.finditer(text)}
    reasons: list[str] = []
    if len(assets) >= MULTI_PART_MIN_COUNT:
        reasons.append("two_assets")
    if len(faults) >= MULTI_PART_MIN_COUNT:
        reasons.append("two_fault_codes")
    if COMPARISON_RE.search(text):
        reasons.append("comparison_word")
    if len(wh_words) >= MULTI_PART_MIN_COUNT and len(codes) >= MULTI_PART_MIN_COUNT:
        reasons.append("two_wh_words_and_codes")
    return {"is_multi_part": bool(reasons), "reasons": reasons}



_SYNONYM_SWAPS = [
    ("overheated", "overheating"),
    ("overheating", "overheated"),
    ("document", "guide"),
    ("fault", "failure"),
    ("covers", "describes"),
    ("elevator", "lift"),
    ("Which document", "What guide"),
    ("which document", "what guide"),
    ("inspection", "check"),
    ("remedy", "fix"),
]


def stub_paraphrase_variants(question: str) -> list[str]:
    """Deterministic fake paraphrases (NOT model output)."""
    swapped = question
    for old, new in _SYNONYM_SWAPS:
        # Word-boundary swaps only: a naive str.replace turns
        # "documented" into "guideed" and "overheating" into
        # "overheated" inside longer words.
        swapped = re.sub(r"\b" + re.escape(old) + r"\b", new, swapped)
    stripped = re.sub(r"\s*\([^)]*\)", "", question).strip()
    out: list[str] = []
    for variant in (swapped, stripped):
        variant = variant.strip()
        if variant and variant != question.strip() and variant not in out:
            out.append(variant)
    return out[:MAX_VARIANTS]


def stub_decompose_question(question: str) -> list[str]:
    """Deterministic fake decomposition: split on clause boundaries."""
    parts = re.split(r",\s+and\s+|\s+and\s+|;\s*", question)
    clauses = []
    for part in parts:
        part = part.strip().strip(",")
        if len(part.split()) >= 3:
            clauses.append(part if part.endswith("?") else part + "?")
    return clauses if len(clauses) >= MULTI_PART_MIN_COUNT else [question]



def _parse_variant_lines(text: str, question: str) -> list[str]:
    """Parse one-per-line model output into <= MAX_VARIANTS variants."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]|\-|\*)\s*", "", line).strip()
        if not line or line.lower() == question.strip().lower():
            continue
        if line not in out:
            out.append(line)
        if len(out) >= MAX_VARIANTS:
            break
    return out


def _invoke_chat_model(model, prompt: str) -> str:
    response = model.invoke(prompt)
    content = getattr(response, "content", None)
    return content if isinstance(content, str) else str(response)


async def _ainvoke_chat_model(model, prompt: str) -> str:
    """Async twin of :func:`_invoke_chat_model` (Phase F, R9a)."""
    import asyncio

    ainvoke = getattr(model, "ainvoke", None)
    if callable(ainvoke):
        response = await ainvoke(prompt)
    else:
        response = await asyncio.to_thread(model.invoke, prompt)
    content = getattr(response, "content", None)
    return content if isinstance(content, str) else str(response)


async def acall_generator(generator, question: str):
    """Call a question->list[str] generator on the async path (Phase F)."""
    import asyncio
    import inspect

    if inspect.iscoroutinefunction(generator):
        return await generator(question)
    result = await asyncio.to_thread(generator, question)
    if inspect.isawaitable(result):
        return await result
    return result


def build_live_variant_generator(model=None):
    """Live multi-query generator: chat model + constrained prompt."""
    def generate(question: str) -> list[str]:
        chat = model
        if chat is None:
            from services.rag_mcp_server.rag.runtime.llm_factory import build_chat_model

            chat = build_chat_model()
        text = _invoke_chat_model(chat, EXPANSION_PROMPT.format(question=question))
        return _parse_variant_lines(text, question)

    return generate


def build_live_variant_generator_async(model=None):
    """Async twin of :func:`build_live_variant_generator` (Phase F)."""
    async def generate(question: str) -> list[str]:
        chat = model
        if chat is None:
            from services.rag_mcp_server.rag.runtime.llm_factory import build_chat_model

            chat = build_chat_model()
        text = await _ainvoke_chat_model(chat, EXPANSION_PROMPT.format(question=question))
        return _parse_variant_lines(text, question)

    return generate


def build_live_decomposition_generator(model=None):
    """Live decomposition generator: same lazy-model contract."""
    def generate(question: str) -> list[str]:
        chat = model
        if chat is None:
            from services.rag_mcp_server.rag.runtime.llm_factory import build_chat_model

            chat = build_chat_model()
        text = _invoke_chat_model(chat, DECOMPOSITION_PROMPT.format(question=question))
        return _parse_variant_lines(text, question)

    return generate


def build_live_decomposition_generator_async(model=None):
    """Async twin of :func:`build_live_decomposition_generator` (Phase F)."""
    async def generate(question: str) -> list[str]:
        chat = model
        if chat is None:
            from services.rag_mcp_server.rag.runtime.llm_factory import build_chat_model

            chat = build_chat_model()
        text = await _ainvoke_chat_model(
            chat, DECOMPOSITION_PROMPT.format(question=question)
        )
        return _parse_variant_lines(text, question)

    return generate



def merge_candidate_rows(all_rows: list[list[dict]]) -> list[dict]:
    """Merge per-variant candidate rows into one set for the fusion."""
    by_id: dict[str, list[dict]] = {}
    for rows in all_rows:
        for row in rows:
            by_id.setdefault(row["doc_id"], []).append(row)
    merged: list[dict] = []
    for doc_id, rows in by_id.items():
        best_graph = max(rows, key=lambda r: (r.get("graph_score", 0.0),
                                              r.get("vec_score", 0.0)))
        merged_row = dict(best_graph)
        merged_row["vec_score"] = round(
            sum(float(r.get("vec_score", 0.0)) for r in rows) / len(rows), 4)
        merged_row["graph_score"] = round(
            sum(float(r.get("graph_score", 0.0)) for r in rows) / len(rows), 4)
        merged_row["exact"] = max(int(r.get("exact", 0)) for r in rows)
        merged_row["provenance_variants"] = []
        merged.append(merged_row)
    return merged


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a | b) else 0.0

