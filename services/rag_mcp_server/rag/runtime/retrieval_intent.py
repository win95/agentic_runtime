"""Phase 4 — intent scoring, fusion-style (Query Understanding)."""

from __future__ import annotations

import logging
import math
import re

from services.rag_mcp_server.rag.ontology.canonical.schema import (
    ENTITY_ASSET,
    ENTITY_COMPONENT,
    ENTITY_DOCUMENT,
    REL_DOCUMENTED_BY,
    REL_HAS_COMPONENT,
)
from services.rag_mcp_server.rag.runtime.retrieval_expansion import COMPARISON_RE, FAULT_CODE_RE
from services.rag_mcp_server.rag.runtime.retrieval_fusion import zscores
from services.rag_mcp_server.rag.runtime.retrieval_graph import gazetteer_seeds
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    INTENT_W_EXACT as W_EXACT,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    INTENT_W_GRAPH as W_GRAPH,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    INTENT_W_VEC as W_VEC,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import MULTI_PART_MIN_COUNT

logger = logging.getLogger(__name__)

INTENT_ORDER = [
    "lookup",
    "diagnosis",
    "procedure",
    "comparison",
    "aggregate",
    "unanswerable",
]

# Prototype texts: short English topic phrases, embedded by the
# injected model (see module docstring).
PROTOTYPES: dict[str, str] = {
    "lookup": "fault code guide causes",
    "diagnosis": "fault causes motor temperature vibration",
    "procedure": "guide clean check replace inspection",
    "comparison": "compare motor temperature vibration",
    "aggregate": "codes history",
    "unanswerable": "warranty part number firmware",
}

# Number with a unit: 92C, 12mm, 6.8 mm/s, 4.5 mm/s, 3mm, 6s.
# mm/s before mm before s; a bare year (2026) has no unit and
# does not match.
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:mm/s|mm|°?c|s)\b", re.IGNORECASE)
LIST_COUNT_RE = re.compile(r"\b(list|all|how many|total)\b", re.IGNORECASE)
PLURAL_DOCS_RE = re.compile(r"\bdocuments\b", re.IGNORECASE)
# Supplement to COMPARISON_RE (imported): "more faults" (C06) is
# comparative, and no COMPARISON_RE word appears in that question.
MORE_RE = re.compile(r"\b(more|most|fewer|less|least)\b", re.IGNORECASE)
# Fault-shaped question: asks about a fault, its cause, a leak, or
# a diagnosis. Used by the unanswerable absence rule.
FAULT_WORD_RE = re.compile(
    r"\b(fault|faults|cause|causes|caused|leak|leaks|diagnos\w*)\b",
    re.IGNORECASE,
)

# Lowercase word tokens (hyphenated codes like f-204 stay whole),
# minus a small generic stopword list. Used only for the "does the
# question have content words" check (lookup, seedless) and the
# optional vocabulary-overlap check (unanswerable rule (a)).
_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "by", "at", "from", "it", "its",
    "this", "that", "what", "which", "how", "when", "should", "does",
    "do", "can", "if", "then", "than", "as", "after", "before", "all",
    "each", "every", "one", "two", "also", "only", "no", "not", "but",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def _tokenize(text: str) -> list[str]:
    """Lowercase content-word tokens of ``text`` (stopwords dropped)."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS]


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 when either vector is all zeros."""
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def _asset_type(node_key: str, adjacency: dict) -> str | None:
    """The adjacency's recorded type for a node, or None if unknown."""
    return adjacency.get(node_key, {}).get("type")


def _component_owner(component_key: str, adjacency: dict) -> str | None:
    """Owning asset of a component, via HAS_COMPONENT adjacency edges."""
    for node, entry in adjacency.items():
        for rel, to_key, _to_type in entry.get("neighbors", []):
            if rel == REL_HAS_COMPONENT and to_key == component_key:
                return node
    return None


def _docs_by_asset(doc_links: dict | None, adjacency: dict) -> dict[str, set[str]]:
    """Docs per asset, from injected payload links + DOCUMENTED_BY edges."""
    docs: dict[str, set[str]] = {}
    for doc_id, node_ids in (doc_links or {}).items():
        for node_key in node_ids or []:
            if _asset_type(node_key, adjacency) == ENTITY_ASSET:
                docs.setdefault(node_key, set()).add(doc_id)
    for node, entry in adjacency.items():
        if entry.get("type") != ENTITY_ASSET:
            continue
        for rel, to_key, to_type in entry.get("neighbors", []):
            if rel == REL_DOCUMENTED_BY and to_type == ENTITY_DOCUMENT:
                docs.setdefault(node, set()).add(to_key)
    return docs


def _linked_assets(
    seeds: list[dict], adjacency: dict, doc_links: dict | None
) -> set[str]:
    """Owning asset per seed (Asset seeds resolve to themselves)."""
    assets: set[str] = set()
    for seed in seeds:
        key, kind = seed["key"], seed["type"]
        if kind == ENTITY_ASSET:
            assets.add(key)
        elif kind == ENTITY_COMPONENT:
            owner = _component_owner(key, adjacency)
            if owner:
                assets.add(owner)
        elif kind == ENTITY_DOCUMENT:
            owner = None
            for node_key in (doc_links or {}).get(key, []) or []:
                if _asset_type(node_key, adjacency) == ENTITY_ASSET:
                    owner = node_key
                    break
            if owner is None:
                for _rel, to_key, to_type in adjacency.get(key, {}).get("neighbors", []):
                    if to_type == ENTITY_ASSET:
                        owner = to_key
                        break
            if owner:
                assets.add(owner)
    return assets


def _linked_doc_ids(seeds: list[dict], adjacency: dict) -> set[str]:
    """Docs linked to the seeds: Document seeds + 1-hop doc neighbours."""
    docs = {s["key"] for s in seeds if s["type"] == ENTITY_DOCUMENT}
    for seed in seeds:
        for _rel, to_key, to_type in adjacency.get(seed["key"], {}).get("neighbors", []):
            if to_type == ENTITY_DOCUMENT:
                docs.add(to_key)
    return docs


def _asset_counts(asset_data: dict | None, asset: str) -> tuple[int, int, int]:
    """(faults, sensors, maintenance) for an asset; all 0 when unknown."""
    entry = (asset_data or {}).get(asset) or {}
    return (
        int(entry.get("faults", 0) or 0),
        int(entry.get("sensors", 0) or 0),
        int(entry.get("maintenance", 0) or 0),
    )


def _has_asset_data(
    asset: str, asset_data: dict | None, docs_by_asset: dict[str, set[str]]
) -> bool:
    """Any injected row or doc link behind this asset."""
    faults, sensors, maintenance = _asset_counts(asset_data, asset)
    return bool(faults or sensors or maintenance or docs_by_asset.get(asset))


def graph_plausibility(
    intent: str,
    question: str,
    seeds: list[dict] | None = None,
    adjacency: dict | None = None,
    *,
    asset_data: dict | None = None,
    doc_links: dict | None = None,
    vocabulary: set[str] | None = None,
) -> float:
    """Graph arm for one intent: 0.0 / 0.5 / 1.0 (see module docstring)."""
    if intent not in INTENT_ORDER:
        raise ValueError(f"unknown intent: {intent!r}")
    if adjacency is None:
        raise ValueError(
            "graph_plausibility requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeds = seeds if seeds is not None else gazetteer_seeds(question or "")
    assets = _linked_assets(seeds, adjacency, doc_links)
    docs = _linked_doc_ids(seeds, adjacency)
    docs_by_asset = _docs_by_asset(doc_links, adjacency)
    text = question or ""

    if intent == "lookup":
        if not seeds:
            return 0.5 if _tokenize(text) else 0.0
        if any(_has_asset_data(a, asset_data, docs_by_asset) for a in assets) or docs:
            return 1.0
        return 0.5

    if intent == "diagnosis":
        if any(_asset_counts(asset_data, a)[0] > 0 for a in assets):
            return 1.0
        if any(_asset_counts(asset_data, a)[1] > 0 for a in assets):
            return 0.5
        return 0.0

    if intent == "procedure":
        return 1.0 if docs else 0.0

    if intent == "comparison":
        asset_seeds = {s["key"] for s in seeds if s["type"] == ENTITY_ASSET}
        fault_codes = {m.group(0).upper() for m in FAULT_CODE_RE.finditer(text)}
        if len(asset_seeds) >= MULTI_PART_MIN_COUNT or len(fault_codes) >= MULTI_PART_MIN_COUNT:
            return 1.0
        return 0.0

    if intent == "aggregate":
        list_wording = bool(LIST_COUNT_RE.search(text) or PLURAL_DOCS_RE.search(text))
        if not list_wording:
            return 0.0
        if any(_asset_counts(asset_data, a)[0] > 0 for a in assets) or any(
            docs_by_asset.get(a) for a in assets
        ):
            return 1.0
        return 0.5

    # unanswerable: scores from the ABSENCE of links/data.
    if vocabulary is not None and not seeds and not (set(_tokenize(text)) & vocabulary):
        return 1.0
    fault_shaped = bool(FAULT_WORD_RE.search(text) or FAULT_CODE_RE.search(text))
    if asset_data is not None and assets and fault_shaped:
        if all(_asset_counts(asset_data, a)[0] == 0 for a in assets):
            return 1.0
    return 0.0


def exact_signal(intent: str, question: str) -> int:
    """Exact arm for one intent: 0 or 1 (see module docstring)."""
    if intent not in INTENT_ORDER:
        raise ValueError(f"unknown intent: {intent!r}")
    text = question or ""
    if intent == "lookup":
        return 1 if NUMBER_RE.search(text) else 0
    if intent == "diagnosis":
        return 1 if (FAULT_CODE_RE.search(text) or NUMBER_RE.search(text)) else 0
    if intent == "comparison":
        return 1 if (COMPARISON_RE.search(text) or MORE_RE.search(text)) else 0
    if intent == "aggregate":
        return 1 if (LIST_COUNT_RE.search(text) or PLURAL_DOCS_RE.search(text)) else 0
    # procedure / unanswerable: no lexical exact signal (documented).
    return 0


def score_intents(
    question: str,
    *,
    seeds: list[dict] | None = None,
    embeddings=None,
    adjacency: dict | None = None,
    asset_data: dict | None = None,
    doc_links: dict | None = None,
    vocabulary: set[str] | None = None,
) -> dict:
    """Score all six intents for a question, fusion-style."""
    if adjacency is None:
        raise ValueError(
            "score_intents requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeds = seeds if seeds is not None else gazetteer_seeds(question or "")
    if embeddings is None:
        raw_vec = {intent: 0.0 for intent in INTENT_ORDER}
    else:
        # B4: the question + the 6 static prototypes used to cost 7
        # embed calls per question (and the question was embedded
        # AGAIN in the vector search). All of them go through the
        # shared B13 process cache keyed by (model, text):
        # the prototypes are computed once per model per process,
        # and the question vector is the SAME cached vector the
        # vector search reuses (see search_documents) — one embed
        # per (model, text), not one per call. An embeddings object
        # with no readable model name is not cached (test fakes
        # take this path — call counts stay exact).
        from services.rag_mcp_server.rag.runtime.embedding_cache import cached_embed_query

        q_vec = cached_embed_query(embeddings, question or "")
        raw_vec = {
            intent: _cosine(q_vec, cached_embed_query(embeddings, PROTOTYPES[intent]))
            for intent in INTENT_ORDER
        }
    z_vec = dict(zip(INTENT_ORDER, zscores([raw_vec[i] for i in INTENT_ORDER])))
    scores: dict[str, dict] = {}
    for intent in INTENT_ORDER:
        graph = graph_plausibility(
            intent,
            question,
            seeds,
            adjacency,
            asset_data=asset_data,
            doc_links=doc_links,
            vocabulary=vocabulary,
        )
        exact = exact_signal(intent, question)
        final = W_VEC * z_vec[intent] + W_GRAPH * graph + W_EXACT * exact
        scores[intent] = {
            "vec": round(raw_vec[intent], 4),
            "z_vec": round(z_vec[intent], 4),
            "graph": graph,
            "exact": exact,
            "final": round(final, 4),
        }
    ranked = sorted(scores, key=lambda i: (-scores[i]["final"], INTENT_ORDER.index(i)))
    winner, runner_up = ranked[0], ranked[1]
    return {
        "intent": winner,
        "margin": round(scores[winner]["final"] - scores[runner_up]["final"], 4),
        "scores": scores,
        "weights": {"w_vec": W_VEC, "w_graph": W_GRAPH, "w_exact": W_EXACT},
        "prototypes": dict(PROTOTYPES),
        "seeds": seeds,
    }


async def ascore_intents(
    question: str,
    *,
    seeds: list[dict] | None = None,
    embeddings=None,
    adjacency: dict | None = None,
    asset_data: dict | None = None,
    doc_links: dict | None = None,
    vocabulary: set[str] | None = None,
) -> dict:
    """Async twin of :func:`score_intents` (Phase F, R9a)."""
    if adjacency is None:
        raise ValueError(
            "score_intents requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeds = seeds if seeds is not None else gazetteer_seeds(question or "")
    if embeddings is None:
        raw_vec = {intent: 0.0 for intent in INTENT_ORDER}
    else:
        from services.rag_mcp_server.rag.runtime.embedding_cache import acached_embed_query

        q_vec = await acached_embed_query(embeddings, question or "")
        raw_vec = {}
        for intent in INTENT_ORDER:
            proto_vec = await acached_embed_query(embeddings, PROTOTYPES[intent])
            raw_vec[intent] = _cosine(q_vec, proto_vec)
    z_vec = dict(zip(INTENT_ORDER, zscores([raw_vec[i] for i in INTENT_ORDER])))
    scores: dict[str, dict] = {}
    for intent in INTENT_ORDER:
        graph = graph_plausibility(
            intent,
            question,
            seeds,
            adjacency,
            asset_data=asset_data,
            doc_links=doc_links,
            vocabulary=vocabulary,
        )
        exact = exact_signal(intent, question)
        final = W_VEC * z_vec[intent] + W_GRAPH * graph + W_EXACT * exact
        scores[intent] = {
            "vec": round(raw_vec[intent], 4),
            "z_vec": round(z_vec[intent], 4),
            "graph": graph,
            "exact": exact,
            "final": round(final, 4),
        }
    ranked = sorted(scores, key=lambda i: (-scores[i]["final"], INTENT_ORDER.index(i)))
    winner, runner_up = ranked[0], ranked[1]
    return {
        "intent": winner,
        "margin": round(scores[winner]["final"] - scores[runner_up]["final"], 4),
        "scores": scores,
        "weights": {"w_vec": W_VEC, "w_graph": W_GRAPH, "w_exact": W_EXACT},
        "prototypes": dict(PROTOTYPES),
        "seeds": seeds,
    }
