"""Platform retrieval context assembly (documents only; no ontology imports)."""

from __future__ import annotations

import hashlib
import re

from infra.config import settings

TOTAL_BUDGET_TOKENS = settings.retrieval_total_budget_tokens
GRAPH_RESERVE_TOKENS = settings.retrieval_graph_reserve_tokens
MAX_TRIPLES = settings.retrieval_max_triples
MAX_CHUNKS_PER_DOC = settings.retrieval_max_chunks_per_doc

TRIPLE_TEMPLATES = {
    "HAS_COMPONENT": "{s} has component {o}.",
    "PART_OF": "{s} is part of {o}.",
    "LOCATED_IN": "{s} is located in {o}.",
    "DOCUMENTED_BY": "{s} is documented by {o}.",
    "RELATED_TO": "{s} is related to {o}.",
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def verbalise_triple(subject: str, relation: str, obj: str, source_doc_id: str) -> str:
    template = TRIPLE_TEMPLATES.get(relation, "{s} {r} {o}.")
    sentence = template.format(s=subject, o=obj, r=relation)
    return f"{sentence} [{source_doc_id}]"


def assemble_context(
    ranked_candidates: list[dict],
    triples: list[dict] | None = None,
    *,
    total_budget_tokens: int = TOTAL_BUDGET_TOKENS,
    graph_reserve_tokens: int = GRAPH_RESERVE_TOKENS,
    max_triples: int = MAX_TRIPLES,
) -> dict:
    doc_budget = total_budget_tokens - graph_reserve_tokens
    seen_chunks: set[str] = set()
    seen_texts: set[str] = set()
    per_doc: dict[str, int] = {}
    chosen: list[dict] = []
    used_tokens = 0
    truncated = False

    for i, cand in enumerate(ranked_candidates):
        chunk_id = cand.get("chunk_id", cand.get("doc_id"))
        if chunk_id in seen_chunks:
            continue
        text_key = hashlib.sha256(
            re.sub(r"\s+", " ", (cand.get("content", "") or "").strip().lower()).encode()
        ).hexdigest()
        if text_key in seen_texts:
            continue
        doc_id = cand.get("doc_id", chunk_id)
        if per_doc.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
            continue
        chunk_text = (cand.get("content", "") or "").strip()
        chunk_tokens = (
            estimate_tokens(chunk_text)
            + estimate_tokens(cand.get("title", "") or "")
            + 8
        )
        if i > 0 and used_tokens + chunk_tokens > doc_budget:
            truncated = True
            continue
        seen_chunks.add(chunk_id)
        seen_texts.add(text_key)
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        chosen.append(cand)
        used_tokens += chunk_tokens

    doc_lines = ["## Relevant documents"]
    for i, cand in enumerate(chosen, start=1):
        doc_lines.append(
            f"[D{i}] {cand.get('title', '')} — {cand.get('doc_id', '')}\n"
            f"{(cand.get('content', '') or '').strip()}"
        )
    doc_block = "\n\n".join(doc_lines)

    triple_lines = ["## Related facts from the asset graph"]
    n_triples = 0
    triple_tokens = 0
    for triple in triples or []:
        if n_triples >= max_triples:
            break
        sentence = verbalise_triple(
            triple["subject"],
            triple["relation"],
            triple["object"],
            triple.get("source_doc_id") or "unknown source",
        )
        cost = estimate_tokens(sentence)
        if triple_tokens + cost > graph_reserve_tokens:
            break
        triple_lines.append(sentence)
        triple_tokens += cost
        n_triples += 1
    if n_triples == 0:
        triple_lines.append("(No graph facts linked to the question.)")
    triple_block = "\n".join(triple_lines)

    text = f"{doc_block}\n\n{triple_block}"
    return {
        "text": text,
        "tokens": estimate_tokens(text),
        "n_documents": len(chosen),
        "n_triples": n_triples,
        "truncated": truncated,
        "doc_ids": [c.get("doc_id") for c in chosen],
    }