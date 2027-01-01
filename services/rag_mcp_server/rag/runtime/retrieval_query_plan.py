"""Phase 4 — QueryPlan: link + intent + gated expansion, one object."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from services.rag_mcp_server.rag.runtime.retrieval_decompose import (
    adecompose_question,
    decompose_question,
    detect_multi_part,
)
from services.rag_mcp_server.rag.runtime.retrieval_expansion import (
    FAULT_CODE_RE,
    MAX_VARIANTS,
    acall_generator,
    build_live_variant_generator_async,
    gating_decision,
)
from services.rag_mcp_server.rag.runtime.retrieval_graph import expand_one_hop, gazetteer_seeds
from services.rag_mcp_server.rag.runtime.retrieval_intent import NUMBER_RE, ascore_intents, score_intents

logger = logging.getLogger(__name__)

__all__ = [
    "QueryPlan",
    "build_query_plan",
    "check_rewrite_variants",
]

# Fallback reasons (exact strings; the eval greps for them).
FALLBACK_CONFIDENT = "confident — no expansion"
FALLBACK_NO_LINK = "no confident link"
FALLBACK_NO_VARIANTS = "no usable variants"
FALLBACK_ALL_DROPPED = "all rewrite variants dropped by guardrails"


@dataclass
class QueryPlan:
    """Per-question understanding for the retriever seam."""

    intent: str
    linked_nodes: list[dict] = field(default_factory=list)
    sub_questions: list[dict] = field(default_factory=list)
    rewrite_variants: list[str] = field(default_factory=list)
    confidence: float = 0.0
    gated_off: bool = False
    fallback_reason: str | None = None
    intent_scores: dict = field(default_factory=dict)
    gating: dict = field(default_factory=dict)
    is_multi_part: bool = False
    multi_part_reasons: list[str] = field(default_factory=list)
    related: bool | None = None
    shared_nodes: list[str] = field(default_factory=list)
    base_question: str | None = None
    base_candidate_rows: tuple | None = None



def _norm_code(text: str) -> str:
    """Lowercase, diacritics stripped, separators removed."""
    from services.rag_mcp_server.rag.runtime.retrieval_graph import _strip_diacritics

    return re.sub(r"[-_\s]", "", _strip_diacritics(text).lower())


def _norm_number(text: str) -> str:
    """Lowercase, whitespace removed (units keep their spelling)."""
    return re.sub(r"\s+", "", text.lower())



def check_rewrite_variants(
    question: str,
    variants: list[str],
    *,
    linked_nodes: list[dict],
    adjacency: dict | None = None,
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Guardrail-check paraphrase variants against the original."""
    if adjacency is None:
        raise ValueError(
            "check_rewrite_variants requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    kept: list[str] = []
    dropped: list[str] = []
    reasons: dict[str, list[str]] = {}
    if not linked_nodes and variants:
        # Rule (c): no seeds — every variant is dropped, the
        # original is used verbatim. No per-variant analysis.
        for variant in variants:
            dropped.append(variant)
            reasons[variant] = ["no_seeds"]
        return kept, dropped, reasons

    original_keys = {s["key"] for s in linked_nodes}
    allowed_keys = set(original_keys)
    if linked_nodes:
        allowed_keys |= set(
            expand_one_hop(linked_nodes, adjacency).get("nodes", {})
        )
    fault_codes = {m.group(0) for m in FAULT_CODE_RE.finditer(question or "")}
    norm_fault_codes = {_norm_code(code) for code in fault_codes}
    numbers = {_norm_number(m) for m in NUMBER_RE.findall(question or "")}

    for variant in variants:
        variant_reasons: list[str] = []
        if len(kept) >= MAX_VARIANTS:
            variant_reasons.append("over_cap")
            dropped.append(variant)
            reasons[variant] = variant_reasons
            continue
        # (a) preservation floor.
        variant_keys = {s["key"] for s in gazetteer_seeds(variant)}
        if not original_keys <= variant_keys:
            variant_reasons.append("missing_entities")
        norm_variant_code = _norm_code(variant)
        if any(code not in norm_variant_code for code in norm_fault_codes):
            variant_reasons.append("missing_fault_codes")
        norm_variant_number = _norm_number(variant)
        if any(number not in norm_variant_number for number in numbers):
            variant_reasons.append("missing_numbers")
        # (b) drift cap: no new entity, fault code, or number.
        if not variant_keys <= allowed_keys:
            variant_reasons.append("drift")
        variant_fault_codes = {
            _norm_code(m.group(0)) for m in FAULT_CODE_RE.finditer(variant)
        }
        if not variant_fault_codes <= norm_fault_codes:
            if "drift" not in variant_reasons:
                variant_reasons.append("drift")
        variant_numbers = {
            _norm_number(m) for m in NUMBER_RE.findall(variant)
        }
        if not variant_numbers <= numbers:
            if "drift" not in variant_reasons:
                variant_reasons.append("drift")
        if variant_reasons:
            dropped.append(variant)
            reasons[variant] = variant_reasons
        else:
            kept.append(variant)
    return kept, dropped, reasons



def build_query_plan(
    question: str,
    *,
    retriever=None,
    embeddings=None,
    adjacency: dict | None = None,
    asset_data: dict | None = None,
    doc_links: dict | None = None,
    vocabulary: set[str] | None = None,
    paraphrase_generator=None,
    decomposition_generator=None,
    seeds: list | None = None,
    expansion: dict | None = None,
    adjacency_source: str | None = None,
) -> QueryPlan:
    """Build the QueryPlan for one question."""
    if adjacency is None:
        raise ValueError(
            "build_query_plan requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeds = seeds if seeds is not None else gazetteer_seeds(question or "")
    intent_result = score_intents(
        question or "",
        seeds=seeds,
        embeddings=embeddings,
        adjacency=adjacency,
        asset_data=asset_data,
        doc_links=doc_links,
        vocabulary=vocabulary,
    )
    detection = detect_multi_part(question or "")

    # Gating: on the base retriever's pre-fusion rows when one is
    # available, else gazetteer-miss-only (vector values None =
    # unmeasured, never invented). The rows are kept on the plan so
    # retrieve() reuses them instead of fetching the same question
    # twice (see below).
    plan_rows: tuple | None = None
    if retriever is not None:
        # B3: reuse the caller's prebuilt expansion/adjacency
        # (passed in) instead of rebuilding them inside
        # _candidate_rows; the plan's seeds are the same ones.
        base_rows, _s, _e, _gm = retriever._candidate_rows(
            question or "",
            seeds=seeds,
            expansion=expansion,
            adjacency=adjacency,
            adjacency_source=adjacency_source,
        )
        plan_rows = (base_rows, _s, _e, _gm)
        gating = gating_decision(question or "", base_rows)
    else:
        gating = {
            "triggered": not seeds,
            "reasons": ["gazetteer_miss"] if not seeds else [],
            "top1_vec": None,
            "top2_vec": None,
            "margin_vec": None,
            "has_exact_match": bool(seeds),
        }
    gated_off = not gating["triggered"]

    plan = QueryPlan(
        intent=intent_result["intent"],
        linked_nodes=seeds,
        confidence=intent_result["margin"],
        gated_off=gated_off,
        intent_scores=intent_result["scores"],
        gating=gating,
        is_multi_part=detection["is_multi_part"],
        multi_part_reasons=detection["reasons"],
    )
    if plan_rows is not None:
        plan.base_question = question or ""
        plan.base_candidate_rows = plan_rows

    if gated_off:
        # Cheap + deterministic parts are already on the plan; the
        # expensive/risky parts (generators) are not invoked.
        plan.fallback_reason = FALLBACK_CONFIDENT
        return plan

    if not seeds:
        # Linking failed entirely: no rewrite variants, ever — but
        # decomposition may still split (retrieved as written
        # through the vector arm; see module docstring).
        plan.fallback_reason = FALLBACK_NO_LINK

    # Gate open: decomposition first (Phase 3 precedence).
    sub_questions: list[dict] = []
    related: bool | None = None
    shared_nodes: list[str] = []
    if detection["is_multi_part"]:
        decomposition = decompose_question(
            question or "",
            decomposition_generator=decomposition_generator,
            adjacency=adjacency,
        )
        sub_questions = decomposition["sub_questions"]
        related = decomposition["related"]
        shared_nodes = decomposition["shared_nodes"]
    if sub_questions:
        plan.sub_questions = sub_questions
        plan.related = related
        plan.shared_nodes = shared_nodes
        # If linking failed, fallback_reason stays FALLBACK_NO_LINK:
        # it names the missing link (no rewrite variants were ever
        # built), even though decomposition still split the question.
        if plan.fallback_reason != FALLBACK_NO_LINK:
            plan.fallback_reason = None
        return plan

    # No decomposition: paraphrase fallback (seeds required).
    if not seeds:
        return plan
    if paraphrase_generator is None:
        from services.rag_mcp_server.rag.runtime.retrieval_expansion import build_live_variant_generator

        paraphrase_generator = build_live_variant_generator()
    raw_variants = list(paraphrase_generator(question or "") or [])
    raw_variants = [
        v.strip()
        for v in raw_variants
        if v and v.strip()
        and v.strip().lower() != (question or "").strip().lower()
    ]
    raw_variants = list(dict.fromkeys(raw_variants))[:MAX_VARIANTS]
    if not raw_variants:
        plan.fallback_reason = FALLBACK_NO_VARIANTS
        return plan
    kept, _dropped, _reasons = check_rewrite_variants(
        question or "", raw_variants, linked_nodes=seeds, adjacency=adjacency
    )
    plan.rewrite_variants = kept
    plan.fallback_reason = None if kept else FALLBACK_ALL_DROPPED
    return plan


async def abuild_query_plan(
    question: str,
    *,
    retriever=None,
    embeddings=None,
    adjacency: dict | None = None,
    asset_data: dict | None = None,
    doc_links: dict | None = None,
    vocabulary: set[str] | None = None,
    paraphrase_generator=None,
    decomposition_generator=None,
    seeds: list | None = None,
    expansion: dict | None = None,
    adjacency_source: str | None = None,
) -> QueryPlan:
    """Async twin of :func:`build_query_plan` (Phase F, R9a)."""
    import asyncio

    if adjacency is None:
        raise ValueError(
            "build_query_plan requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeds = seeds if seeds is not None else gazetteer_seeds(question or "")
    intent_result = await ascore_intents(
        question or "",
        seeds=seeds,
        embeddings=embeddings,
        adjacency=adjacency,
        asset_data=asset_data,
        doc_links=doc_links,
        vocabulary=vocabulary,
    )
    detection = detect_multi_part(question or "")

    plan_rows: tuple | None = None
    if retriever is not None:
        acandidate_rows = getattr(retriever, "a_candidate_rows", None)
        if callable(acandidate_rows):
            base_rows, _s, _e, _gm = await acandidate_rows(
                question or "",
                seeds=seeds,
                expansion=expansion,
                adjacency=adjacency,
                adjacency_source=adjacency_source,
            )
        else:
            base_rows, _s, _e, _gm = await asyncio.to_thread(
                retriever._candidate_rows,
                question or "",
                seeds=seeds,
                expansion=expansion,
                adjacency=adjacency,
                adjacency_source=adjacency_source,
            )
        plan_rows = (base_rows, _s, _e, _gm)
        gating = gating_decision(question or "", base_rows)
    else:
        gating = {
            "triggered": not seeds,
            "reasons": ["gazetteer_miss"] if not seeds else [],
            "top1_vec": None,
            "top2_vec": None,
            "margin_vec": None,
            "has_exact_match": bool(seeds),
        }
    gated_off = not gating["triggered"]

    plan = QueryPlan(
        intent=intent_result["intent"],
        linked_nodes=seeds,
        confidence=intent_result["margin"],
        gated_off=gated_off,
        intent_scores=intent_result["scores"],
        gating=gating,
        is_multi_part=detection["is_multi_part"],
        multi_part_reasons=detection["reasons"],
    )
    if plan_rows is not None:
        plan.base_question = question or ""
        plan.base_candidate_rows = plan_rows

    if gated_off:
        plan.fallback_reason = FALLBACK_CONFIDENT
        return plan

    if not seeds:
        plan.fallback_reason = FALLBACK_NO_LINK

    sub_questions: list[dict] = []
    related: bool | None = None
    shared_nodes: list[str] = []
    if detection["is_multi_part"]:
        decomposition = await adecompose_question(
            question or "",
            decomposition_generator=decomposition_generator,
            adjacency=adjacency,
        )
        sub_questions = decomposition["sub_questions"]
        related = decomposition["related"]
        shared_nodes = decomposition["shared_nodes"]
    if sub_questions:
        plan.sub_questions = sub_questions
        plan.related = related
        plan.shared_nodes = shared_nodes
        if plan.fallback_reason != FALLBACK_NO_LINK:
            plan.fallback_reason = None
        return plan

    if not seeds:
        return plan
    if paraphrase_generator is None:
        paraphrase_generator = build_live_variant_generator_async()
    raw_variants = list(
        await acall_generator(paraphrase_generator, question or "") or []
    )
    raw_variants = [
        v.strip()
        for v in raw_variants
        if v and v.strip()
        and v.strip().lower() != (question or "").strip().lower()
    ]
    raw_variants = list(dict.fromkeys(raw_variants))[:MAX_VARIANTS]
    if not raw_variants:
        plan.fallback_reason = FALLBACK_NO_VARIANTS
        return plan
    kept, _dropped, _reasons = check_rewrite_variants(
        question or "", raw_variants, linked_nodes=seeds, adjacency=adjacency
    )
    plan.rewrite_variants = kept
    plan.fallback_reason = None if kept else FALLBACK_ALL_DROPPED
    return plan
