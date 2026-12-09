"""Neo4j 1-hop expansion + per-candidate graph features — Phases 1–2"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import unicodedata

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.rag.ontology.canonical.schema import (
    DEFAULT_RELATION_TYPE,
    ENTITY_ASSET,
    ENTITY_BUILDING,
    ENTITY_COMPONENT,
    ENTITY_DOCUMENT,
    REL_DOCUMENTED_BY,
    REL_HAS_COMPONENT,
    REL_LOCATED_IN,
    REL_PART_OF,
    REL_RELATED_TO,
    UNKNOWN_NODE_TYPE,
)
from services.rag_mcp_server.rag.runtime.retrieval_fusion import zscores
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    G5_DIRECT,
    G5_ONE_HOP,
    GRAPH_PATH_HOP_ADJ,
    GRAPH_PATH_SCORE_MAX,
    GRAPH_PATH_SCORE_MIN,
    GRAPH_PATH_SEED_BONUS,
    GRAPH_PATH_SEED_BONUS_CAP,
    GRAPH_PATH_W_G4,
    GRAPH_PATH_W_G5,
    TRACE_SCORE_PRECISION,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    GRAPH_W_COVERAGE as W_COVERAGE,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    GRAPH_W_PATH as W_PATH,
)
from services.rag_mcp_server.rag.runtime.retrieval_weights import (
    GRAPH_W_PPR as W_PPR,
)

logger = logging.getLogger(__name__)

# Keys are the canonical relation names (ontology/canonical/schema.py):
# renaming a relation touches schema.py only.
RELATION_WEIGHTS: dict[str, float] = {
    REL_DOCUMENTED_BY: 1.00,
    REL_HAS_COMPONENT: 0.90,
    REL_PART_OF: 0.90,
    REL_LOCATED_IN: 0.40,
    REL_RELATED_TO: 0.25,
}
# LOCATED_IN through a hub building (degree > HUB_DEGREE) is weaker.
# Ops values live in app/config.py; the names below are aliases so
# existing imports keep working.
HUB_DEGREE = settings.retrieval_hub_degree
HUB_LOCATED_IN_WEIGHT = settings.retrieval_hub_located_in_weight
HOP_DECAY = settings.retrieval_hop_decay

ALLOWED_RELATIONS = frozenset(RELATION_WEIGHTS)

# Caps (§3.2, locked).
MAX_FANOUT_PER_TYPE = settings.retrieval_max_fanout_per_type
MAX_EXPANSION_NODES = settings.retrieval_max_expansion_nodes
# 150 ms Neo4j budget, report §3.2.
DEFAULT_TIMEOUT_SECONDS = settings.retrieval_default_timeout_seconds
# B9: the live-adjacency build gets its OWN budget, separate from
# the expansion's 150 ms — it serves PPR/coverage/hub over up to
# ~200 nodes, and sharing the expansion budget meant it almost
# certainly exhausted mid-way on non-localhost Neo4j.
# 300 ms Neo4j budget.
LIVE_ADJACENCY_TIMEOUT_SECONDS = settings.retrieval_live_adjacency_timeout_seconds

# Live-adjacency cap (Phase 5 follow-up): the PPR candidate subgraph
# is <= ~200 nodes by design (report §11.3 PPR cap). The live builder
# counts seeds + expansion + second-hop nodes against this cap.

MAX_LIVE_ADJACENCY_NODES = settings.retrieval_max_live_adjacency_nodes


# graph_score = W_PPR * ppr_norm + W_PATH * z(path_term)
#             + W_COVERAGE * coverage
#   ppr_norm  = log1p(PPR) then min-max to [0, 1] per query
#               (report §4.7: "PPR via log then min-max")
#   path_term = graph_score (G1/G2/G4/G5) minus the hub
#               penalty (G8, below); z = per-query z-score clipped
#               to [-2, 2] (``runtime/retrieval_fusion.py``)
#   coverage  = G6, raw fraction in [0, 1] (NOT z-scored)
# The hub penalty lives INSIDE the path term (not subtracted from
# the final graph_score): on a live graph a hub can have degree
# 200+ (log1p ~ 5.3), and subtracting that from the final score
# would let one hub dominate the fusion; inside the z-scored path
# term the penalty saturates at z = -2. Prototyped placements:
# subtractive-on-final and inside-path both fix M08 at lambda 1.0,
# inside-path is strictly safer live (see docs/hybrid-retrieval-
# phase2.md). W_PPR = 0 is the PPR ablation flag (no renormalising
# of the surviving sub-weights — the path:coverage ratio stays
# 0.30:0.25, so the ablation measures PPR alone).
# Hub penalty (G8): HUB_LAMBDA * log(1 + degree(transit node)),
# subtracted from the path term, only when the best path transits
# through a Building or a generic Document (report §4.3/§4.1 G8:
# "penalise paths through hub Buildings / generic Documents").
# Prototyped lambda sweep on the blurred setup: 0.6–1.25 all give
# identical numbers (the z-clip saturates the effect), so 1.0 —
# the full log-degree value — is used, not a tuned knife-edge.
HUB_LAMBDA = 1.0
HUB_TRANSIT_TYPES = frozenset({ENTITY_BUILDING, ENTITY_DOCUMENT})

# Seeds come ONLY from the dynamic gazetteer (see module docstring
# and ``refresh_gazetteer_codes`` below). No hardcoded patterns.
# The dynamic matcher reuses the Phase 4 normalisation: verbatim
# hits score 1.0, separator / diacritics variants score 0.8.

NORMALISED_CONFIDENCE = 0.8

_SEP = r"[-_\s]*"  # optional separator(s) between code parts


def _strip_diacritics(text: str) -> str:
    """NFKD strip of combining marks; Vietnamese đ/Đ are not"""
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    return stripped.replace("đ", "d").replace("Đ", "D")


def _node_type(key: str) -> str:
    if key.startswith("building-"):
        return "Building"
    if key.startswith("doc-"):
        return "Document"
    if re.match(r"^O\d{2}$", key):
        return "Asset"
    return "Component"


def gazetteer_seeds(question: str) -> list[dict]:
    """Deterministic seed entities from a question."""
    return _dynamic_gazetteer_seeds(question)


# See the module docstring for the contract. Summary:
# - ``refresh_gazetteer_codes(store=None)`` is the ONLY way keys
#   enter the cache; it is called explicitly by the live factory
#   (and by hand), never on a timer, never implicitly by
#   ``gazetteer_seeds``.
# - The cache is in-memory only, no TTL. ``clear_gazetteer_codes``
#   empties it (the gazetteer then links nothing until refreshed).
# - A refresh fetches ALL FOUR labels first and only commits on
#   full success: any store failure leaves the cache EMPTY and
#   never raises.
# - Fault codes are not fetched: there is no Fault entity type.
#   A fault code links nothing.
# - Dynamic matching reuses the Phase 4 normalisation: verbatim
#   (case-insensitive whole-token) hits score 1.0, separator /
#   diacritics variants score 0.8, and a 1.0 twin always wins the
#   dedup. Patterns are compiled once at refresh, not per question.
# - Scores, fusion weights, guardrails and gating are untouched:
#   this only changes WHICH keys can become seeds.

_DYNAMIC_ENTITY_TYPES: tuple[tuple[str, str], ...] = (
    (ENTITY_ASSET, "assets"),
    (ENTITY_COMPONENT, "components"),
    (ENTITY_BUILDING, "buildings"),
    (ENTITY_DOCUMENT, "documents"),
)

_DYNAMIC_CODES: dict[str, list[str]] = {}
_DYNAMIC_PATTERNS: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = []

# B7: once-per-process refresh flag. The gazetteer keys change only
# when the ontology changes (seed / drain), so re-fetching them on
# every retriever build (4 Neo4j calls per build) is pure waste.
# ``refresh_gazetteer_codes`` with no explicit store returns the
# cached summary when a refresh already succeeded in this process
# RECENTLY (within ``_GAZETTEER_REFRESH_MIN_INTERVAL_SECONDS``) —
# the interval, not a bare boolean, is deliberate: the seed's
# synchronous drain runs in the seed process, not in the worker, so
# a bare once-per-process flag would leave a long-running worker's
# cache stale forever after a seed (the old per-build refresh
# self-healed on the next query). The 60 s interval (the drain
# cadence) keeps the saving — builds minutes apart re-fetch at
# most once a minute — and self-heals after any seed within 60 s.
# A refresh that FAILS never updates the timestamp (the next build
# retries — fail-closed is preserved: a failed refresh leaves the
# cache EMPTY). An explicitly passed store always refreshes for
# real (an explicit refresh request — tests and manual calls), and
# ``force=True`` refreshes regardless (drain / seed after a write).
_GAZETTEER_REFRESH_MIN_INTERVAL_SECONDS = (
    settings.retrieval_gazetteer_refresh_min_interval_seconds
)
_GAZETTEER_LAST_REFRESH: float = 0.0
_GAZETTEER_SUMMARY: dict | None = None


def _dynamic_key_parts(key: str) -> list[str]:
    """Atomic parts of a key for the normalised-variant pattern."""
    parts: list[str] = []
    for segment in re.split(r"[^A-Za-z0-9]+", _strip_diacritics(key.lower())):
        parts.extend(re.findall(r"[A-Za-z]+|[0-9]+", segment))
    return parts


def _dynamic_patterns_for(
    key: str,
) -> tuple[re.Pattern[str], re.Pattern[str]] | None:
    """(verbatim, variant) patterns for one cached key, or None."""
    parts = _dynamic_key_parts(key)
    if not parts:
        return None
    verbatim = re.compile(r"\b" + re.escape(key.lower()) + r"\b")
    variant = re.compile(r"\b" + _SEP.join(re.escape(part) for part in parts) + r"\b")
    return verbatim, variant


def refresh_gazetteer_codes(store=None, *, force: bool = False) -> dict:
    """Load the live ontology's entity keys into the gazetteer cache."""
    global _DYNAMIC_CODES, _DYNAMIC_PATTERNS, _GAZETTEER_LAST_REFRESH, _GAZETTEER_SUMMARY
    if (
        store is None
        and not force
        and _GAZETTEER_SUMMARY is not None
        and time.monotonic() - _GAZETTEER_LAST_REFRESH
        < _GAZETTEER_REFRESH_MIN_INTERVAL_SECONDS
    ):
        return dict(_GAZETTEER_SUMMARY)
    try:
        from services.rag_mcp_server.rag.ontology.knowledge.graph_query import list_entity_keys

        fetched: dict[str, list[str]] = {}
        for entity_type, _summary_key in _DYNAMIC_ENTITY_TYPES:
            fetched[entity_type] = list_entity_keys(entity_type, store=store)
    except Exception as exc:  # noqa: BLE001 — refresh must never raise
        logger.warning("dynamic gazetteer refresh failed: %s", exc)
        _DYNAMIC_CODES = {}
        _DYNAMIC_PATTERNS = []
        _GAZETTEER_LAST_REFRESH = 0.0
        _GAZETTEER_SUMMARY = None
        return {
            "assets": 0,
            "components": 0,
            "buildings": 0,
            "documents": 0,
            "source": "unreachable",
        }
    codes: dict[str, list[str]] = {}
    patterns: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = []
    for entity_type, _summary_key in _DYNAMIC_ENTITY_TYPES:
        keys = sorted(set(fetched[entity_type]))
        codes[entity_type] = keys
        for key in keys:
            built = _dynamic_patterns_for(key)
            if built is not None:
                patterns.append((entity_type, key, built[0], built[1]))
    # Commit only on full success: a second refresh replaces the
    # cache wholesale, so no stale keys survive it.
    _DYNAMIC_CODES = codes
    _DYNAMIC_PATTERNS = patterns
    _GAZETTEER_LAST_REFRESH = time.monotonic()
    _GAZETTEER_SUMMARY = {
        "assets": len(codes[ENTITY_ASSET]),
        "components": len(codes[ENTITY_COMPONENT]),
        "buildings": len(codes[ENTITY_BUILDING]),
        "documents": len(codes[ENTITY_DOCUMENT]),
        "source": "ontology",
    }
    return dict(_GAZETTEER_SUMMARY)


def clear_gazetteer_codes() -> None:
    """Drop the dynamic cache: the gazetteer links nothing until refreshed."""
    global _DYNAMIC_CODES, _DYNAMIC_PATTERNS, _GAZETTEER_LAST_REFRESH, _GAZETTEER_SUMMARY
    _DYNAMIC_CODES = {}
    _DYNAMIC_PATTERNS = []
    _GAZETTEER_LAST_REFRESH = 0.0
    _GAZETTEER_SUMMARY = None


async def arefresh_gazetteer_codes(store=None, *, force: bool = False) -> dict:
    """Async twin of :func:`refresh_gazetteer_codes` (Phase F, R9a)."""
    global _DYNAMIC_CODES, _DYNAMIC_PATTERNS, _GAZETTEER_LAST_REFRESH, _GAZETTEER_SUMMARY
    if (
        store is None
        and not force
        and _GAZETTEER_SUMMARY is not None
        and time.monotonic() - _GAZETTEER_LAST_REFRESH
        < _GAZETTEER_REFRESH_MIN_INTERVAL_SECONDS
    ):
        return dict(_GAZETTEER_SUMMARY)
    try:
        from services.rag_mcp_server.rag.ontology.knowledge.graph_query import list_entity_keys

        fetched: dict[str, list[str]] = {}
        for entity_type, _summary_key in _DYNAMIC_ENTITY_TYPES:
            fetched[entity_type] = await asyncio.to_thread(
                list_entity_keys, entity_type, store=store
            )
    except Exception as exc:  # noqa: BLE001 — refresh must never raise
        logger.warning("dynamic gazetteer refresh failed: %s", exc)
        _DYNAMIC_CODES = {}
        _DYNAMIC_PATTERNS = []
        _GAZETTEER_LAST_REFRESH = 0.0
        _GAZETTEER_SUMMARY = None
        return {
            "assets": 0,
            "components": 0,
            "buildings": 0,
            "documents": 0,
            "source": "unreachable",
        }
    codes: dict[str, list[str]] = {}
    patterns: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = []
    for entity_type, _summary_key in _DYNAMIC_ENTITY_TYPES:
        keys = sorted(set(fetched[entity_type]))
        codes[entity_type] = keys
        for key in keys:
            built = _dynamic_patterns_for(key)
            if built is not None:
                patterns.append((entity_type, key, built[0], built[1]))
    _DYNAMIC_CODES = codes
    _DYNAMIC_PATTERNS = patterns
    _GAZETTEER_LAST_REFRESH = time.monotonic()
    _GAZETTEER_SUMMARY = {
        "assets": len(codes[ENTITY_ASSET]),
        "components": len(codes[ENTITY_COMPONENT]),
        "buildings": len(codes[ENTITY_BUILDING]),
        "documents": len(codes[ENTITY_DOCUMENT]),
        "source": "ontology",
    }
    return dict(_GAZETTEER_SUMMARY)


def _dynamic_gazetteer_seeds(question: str) -> list[dict]:
    """Seeds from the dynamic cache only."""
    text = (question or "").lower()
    norm_text = _strip_diacritics(text)
    best: dict[str, dict] = {}
    for node_type, key, verbatim_re, variant_re in _DYNAMIC_PATTERNS:
        match = verbatim_re.search(text)
        if match is not None:
            current = best.get(key)
            if current is None or current["confidence"] < 1.0:
                best[key] = {
                    "type": node_type,
                    "key": key,
                    "confidence": 1.0,
                    "position": match.start(),
                }
            continue
        match = variant_re.search(norm_text)
        if match is not None and key not in best:
            best[key] = {
                "type": node_type,
                "key": key,
                "confidence": NORMALISED_CONFIDENCE,
                "position": match.start(),
            }
    ordered = sorted(best.values(), key=lambda seed: seed["position"])
    return [
        {"type": seed["type"], "key": seed["key"], "confidence": seed["confidence"]}
        for seed in ordered
    ]


# adjacency: node key -> {"type": str, "neighbors": [(rel, to_key, to_type)]}
# Edges are stored directed as modelled, but distance/path features
# are computed on the underlying undirected graph (report §3.2).

def node_degree(adjacency: dict, key: str) -> int:
    return len(adjacency.get(key, {}).get("neighbors", []))


def _relation_weight(rel: str, via_key: str, adjacency: dict) -> float:
    if rel == REL_LOCATED_IN and node_degree(adjacency, via_key) > HUB_DEGREE:
        return HUB_LOCATED_IN_WEIGHT
    weight = RELATION_WEIGHTS.get(rel)
    if weight is None:
        # An unlisted relation scores 0.0 — but never silently: a
        # relation the schema does not know is a data problem, not
        # a weak edge.
        logger.warning("graph relation %r has no weight; scoring 0.0", rel)
        return 0.0
    return weight


def expand_one_hop(
    seeds: list[dict],
    adjacency: dict,
    *,
    max_fanout_per_type: int = MAX_FANOUT_PER_TYPE,
    max_nodes: int = MAX_EXPANSION_NODES,
) -> dict:
    """1-hop expansion from seeds over the allowlisted relations."""
    nodes: dict[str, dict] = {}
    truncated = False
    for seed in seeds:
        seed_key = seed["key"]
        by_type: dict[str, list] = {}
        for rel, to_key, to_type in adjacency.get(seed_key, {}).get("neighbors", []):
            if rel not in ALLOWED_RELATIONS or to_key == seed_key:
                continue
            by_type.setdefault(rel, []).append((to_key, to_type))
        for rel, neighbours in by_type.items():
            neighbours.sort(key=lambda item: item[0])
            if len(neighbours) > max_fanout_per_type:
                truncated = True
            for to_key, to_type in neighbours[:max_fanout_per_type]:
                if to_key in nodes:
                    continue
                if len(nodes) >= max_nodes:
                    truncated = True
                    break
                nodes[to_key] = {
                    "type": to_type,
                    "rel": rel,
                    "from_seed": seed_key,
                    "via_hub": rel == REL_LOCATED_IN
                    and node_degree(adjacency, to_key) > HUB_DEGREE,
                }
            if len(nodes) >= max_nodes:
                truncated = True
                break
        if len(nodes) >= max_nodes:
            truncated = True
            break
    return {"nodes": nodes, "truncated": truncated, "nodes_returned": len(nodes)}


def expand_via_graph_query(
    seeds: list[dict],
    *,
    store=None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    """1-hop expansion through the live graph_query read functions."""
    from services.rag_mcp_server.rag.ontology.knowledge.graph_query import neighbors_many as graph_neighbors_many

    started = time.monotonic()
    if time.monotonic() - started > timeout_seconds:
        return {"nodes": {}, "truncated": True, "nodes_returned": 0}
    try:
        grouped = graph_neighbors_many(
            [(seed["type"], seed["key"]) for seed in seeds],
            limit_per_key=MAX_FANOUT_PER_TYPE * 4,
            store=store,
        )
    except Exception as exc:  # noqa: BLE001 — graph is advisory only
        logger.warning("graph expansion failed: %s", exc)
        return {"nodes": {}, "truncated": True, "nodes_returned": 0, "error": str(exc)}
    nodes: dict[str, dict] = {}
    truncated = False
    for seed in seeds:
        rows = grouped.get(seed["key"], [])
        by_type: dict[str, list] = {}
        for row in rows:
            if row.get("type") not in ALLOWED_RELATIONS:
                continue
            by_type.setdefault(row["type"], []).append(row)
        for rel, group in by_type.items():
            group.sort(key=lambda r: r.get("to") or "")
            if len(group) > MAX_FANOUT_PER_TYPE:
                truncated = True
            for row in group[:MAX_FANOUT_PER_TYPE]:
                to_key = row.get("to")
                if not to_key or to_key in nodes:
                    continue
                if len(nodes) >= MAX_EXPANSION_NODES:
                    truncated = True
                    break
                nodes[to_key] = {
                    "type": row.get("to_label") or UNKNOWN_NODE_TYPE,
                    "rel": rel,
                    "from_seed": seed["key"],
                    "via_hub": False,
                }
    return {"nodes": nodes, "truncated": truncated, "nodes_returned": len(nodes)}


async def aexpand_via_graph_query(
    seeds: list[dict],
    *,
    store=None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    """Async twin of :func:`expand_via_graph_query` (Phase F, R9a)."""
    from services.rag_mcp_server.rag.ontology.knowledge.graph_query import neighbors_many as graph_neighbors_many

    started = time.monotonic()
    if time.monotonic() - started > timeout_seconds:
        return {"nodes": {}, "truncated": True, "nodes_returned": 0}
    try:
        grouped = await asyncio.to_thread(
            graph_neighbors_many,
            [(seed["type"], seed["key"]) for seed in seeds],
            limit_per_key=MAX_FANOUT_PER_TYPE * 4,
            store=store,
        )
    except Exception as exc:  # noqa: BLE001 — graph is advisory only
        logger.warning("graph expansion failed: %s", exc)
        return {"nodes": {}, "truncated": True, "nodes_returned": 0, "error": str(exc)}
    nodes: dict[str, dict] = {}
    truncated = False
    for seed in seeds:
        rows = grouped.get(seed["key"], [])
        by_type: dict[str, list] = {}
        for row in rows:
            if row.get("type") not in ALLOWED_RELATIONS:
                continue
            by_type.setdefault(row["type"], []).append(row)
        for rel, group in by_type.items():
            group.sort(key=lambda r: r.get("to") or "")
            if len(group) > MAX_FANOUT_PER_TYPE:
                truncated = True
            for row in group[:MAX_FANOUT_PER_TYPE]:
                to_key = row.get("to")
                if not to_key or to_key in nodes:
                    continue
                if len(nodes) >= MAX_EXPANSION_NODES:
                    truncated = True
                    break
                nodes[to_key] = {
                    "type": row.get("to_label") or UNKNOWN_NODE_TYPE,
                    "rel": rel,
                    "from_seed": seed["key"],
                    "via_hub": False,
                }
    return {"nodes": nodes, "truncated": truncated, "nodes_returned": len(nodes)}


def _live_adjacency_edge(
    adjacency: dict, from_key: str, rel: str, to_key: str, to_type: str
) -> None:
    """Add one undirected edge (both directions), deduped."""
    forward = (rel, to_key, to_type)
    if forward not in adjacency[from_key]["neighbors"]:
        adjacency[from_key]["neighbors"].append(forward)
    back_type = adjacency[from_key]["type"]
    backward = (rel, from_key, back_type)
    if backward not in adjacency[to_key]["neighbors"]:
        adjacency[to_key]["neighbors"].append(backward)


def build_expansion_adjacency(seeds: list[dict], expansion: dict) -> dict:
    """Seeds + expansion nodes + their seed->node edges only."""
    adjacency: dict[str, dict] = {}

    def _ensure(key: str, node_type: str) -> None:
        adjacency.setdefault(key, {"type": node_type, "neighbors": []})

    seed_types = {s["key"]: s.get("type") or UNKNOWN_NODE_TYPE for s in seeds}
    for seed in seeds:
        _ensure(seed["key"], seed_types[seed["key"]])
    for to_key, node in (expansion.get("nodes") or {}).items():
        _ensure(to_key, node.get("type") or UNKNOWN_NODE_TYPE)
        from_seed = node.get("from_seed")
        if from_seed in adjacency:
            _live_adjacency_edge(
                adjacency,
                from_seed,
                node.get("rel") or DEFAULT_RELATION_TYPE,
                to_key,
                node.get("type") or UNKNOWN_NODE_TYPE,
            )
    for entry in adjacency.values():
        entry["neighbors"] = sorted(set(entry["neighbors"]), key=lambda e: (e[1], e[0]))
    return adjacency


def build_live_adjacency(
    seeds: list[dict],
    expansion: dict,
    *,
    store=None,
    timeout_seconds: float = LIVE_ADJACENCY_TIMEOUT_SECONDS,
    max_nodes: int = MAX_LIVE_ADJACENCY_NODES,
) -> dict:
    """Live adjacency for PPR (G7), coverage (G6) and hub (G8)."""
    from services.rag_mcp_server.rag.ontology.knowledge.graph_query import neighbors_many as graph_neighbors_many

    adjacency: dict[str, dict] = {}

    def _ensure(key: str, node_type: str) -> None:
        adjacency.setdefault(key, {"type": node_type, "neighbors": []})

    for seed in seeds:
        _ensure(seed["key"], seed.get("type") or UNKNOWN_NODE_TYPE)
    expansion_nodes = expansion.get("nodes") or {}
    for key, node in expansion_nodes.items():
        _ensure(key, node.get("type") or UNKNOWN_NODE_TYPE)

    started = time.monotonic()
    truncated = False
    # Seeds may also appear as expansion nodes (the live expansion
    # does not exclude them); dedup so each node is fetched once.
    # B9: BFS by LEVELS — one batched neighbors_many call per
    # level, not one call per node. A level's nodes are processed
    # in queue order and discoveries append in discovery order,
    # exactly as the old per-node loop did, so the result is
    # identical for the same store contents.
    level = list(dict.fromkeys([s["key"] for s in seeds] + sorted(expansion_nodes)))
    queued = set(level)
    while level:
        if time.monotonic() - started > timeout_seconds:
            truncated = True
            break
        # Limit 200 per key (the graph_query max): degree fidelity
        # matters for PPR/hub — truncating a node's neighbour list
        # at the expansion fan-out (40) would understate real hub
        # degrees. The total-node cap above bounds the memory
        # instead. neighbours_many sorts per key and caps at
        # limit_per_key, so rows arrive in deterministic order.
        grouped = graph_neighbors_many(
            [(adjacency[key]["type"], key) for key in level],
            limit_per_key=200,
            store=store,
        )
        next_level: list[str] = []
        for key in level:
            rows = grouped.get(key, [])
            for row in rows:
                rel = row.get("type")
                to_key = row.get("to")
                if rel not in ALLOWED_RELATIONS or not to_key or to_key == key:
                    continue
                to_type = row.get("to_label") or UNKNOWN_NODE_TYPE
                if to_key not in adjacency:
                    if len(adjacency) >= max_nodes:
                        truncated = True
                        continue
                    _ensure(to_key, to_type)
                    if to_key not in queued:
                        queued.add(to_key)
                        next_level.append(to_key)
                _live_adjacency_edge(adjacency, key, rel, to_key, to_type)
        level = next_level
    for entry in adjacency.values():
        entry["neighbors"] = sorted(set(entry["neighbors"]), key=lambda e: (e[1], e[0]))
    if truncated:
        logger.warning(
            "live adjacency truncated: %d nodes (cap %d, budget %.3fs)",
            len(adjacency),
            max_nodes,
            timeout_seconds,
        )
    return adjacency


async def abuild_live_adjacency(
    seeds: list[dict],
    expansion: dict,
    *,
    store=None,
    timeout_seconds: float = LIVE_ADJACENCY_TIMEOUT_SECONDS,
    max_nodes: int = MAX_LIVE_ADJACENCY_NODES,
) -> dict:
    """Async twin of :func:`build_live_adjacency` (Phase F, R9a)."""
    from services.rag_mcp_server.rag.ontology.knowledge.graph_query import neighbors_many as graph_neighbors_many

    adjacency: dict[str, dict] = {}

    def _ensure(key: str, node_type: str) -> None:
        adjacency.setdefault(key, {"type": node_type, "neighbors": []})

    for seed in seeds:
        _ensure(seed["key"], seed.get("type") or UNKNOWN_NODE_TYPE)
    expansion_nodes = expansion.get("nodes") or {}
    for key, node in expansion_nodes.items():
        _ensure(key, node.get("type") or UNKNOWN_NODE_TYPE)

    started = time.monotonic()
    truncated = False
    level = list(dict.fromkeys([s["key"] for s in seeds] + sorted(expansion_nodes)))
    queued = set(level)
    while level:
        if time.monotonic() - started > timeout_seconds:
            truncated = True
            break
        grouped = await asyncio.to_thread(
            graph_neighbors_many,
            [(adjacency[key]["type"], key) for key in level],
            limit_per_key=200,
            store=store,
        )
        next_level: list[str] = []
        for key in level:
            rows = grouped.get(key, [])
            for row in rows:
                rel = row.get("type")
                to_key = row.get("to")
                if rel not in ALLOWED_RELATIONS or not to_key or to_key == key:
                    continue
                to_type = row.get("to_label") or UNKNOWN_NODE_TYPE
                if to_key not in adjacency:
                    if len(adjacency) >= max_nodes:
                        truncated = True
                        continue
                    _ensure(to_key, to_type)
                    if to_key not in queued:
                        queued.add(to_key)
                        next_level.append(to_key)
                _live_adjacency_edge(adjacency, key, rel, to_key, to_type)
        level = next_level
    for entry in adjacency.values():
        entry["neighbors"] = sorted(set(entry["neighbors"]), key=lambda e: (e[1], e[0]))
    if truncated:
        logger.warning(
            "live adjacency truncated: %d nodes (cap %d, budget %.3fs)",
            len(adjacency),
            max_nodes,
            timeout_seconds,
        )
    return adjacency



def doc_linked_nodes(doc_id: str, payload: dict | None = None) -> list[str]:
    """Node ids a doc is linked to, from its Qdrant payload only."""
    if payload and payload.get("node_ids"):
        return list(payload["node_ids"])
    return []


def seed_coverage(doc_id: str, seeds: list[dict], adjacency: dict, *, max_hops: int = 2) -> float:
    """G6 seed coverage (report §4.1): ``|{seeds within 2 hops of d}| / |S|``."""
    if not seeds:
        return 0.0
    seen = {doc_id}
    frontier = {doc_id}
    for _ in range(max_hops):
        nxt: set[str] = set()
        for node in frontier:
            for _rel, to_key, _to_type in adjacency.get(node, {}).get("neighbors", []):
                if to_key not in seen:
                    seen.add(to_key)
                    nxt.add(to_key)
        frontier = nxt
    seed_keys = {s["key"] for s in seeds}
    return round(len(seen & seed_keys) / len(seed_keys), TRACE_SCORE_PRECISION)


def graph_features(
    doc_id: str,
    seeds: list[dict],
    expansion: dict,
    adjacency: dict,
    *,
    payload: dict | None = None,
    ppr_scores: dict | None = None,
) -> dict:
    """G1/G2/G4/G5 for one candidate doc, against the seed set."""
    seed_keys = {s["key"] for s in seeds}
    seed_assets = {s["key"] for s in seeds if s["type"] == ENTITY_ASSET}
    seed_comps = {s["key"] for s in seeds if s["type"] == ENTITY_COMPONENT}
    linked = doc_linked_nodes(doc_id, payload)
    linked_set = set(linked)
    expanded = expansion.get("nodes", {})

    # Best path: (path_score, hops, rels tuple, transit node or None).
    best = (0.0, None, (), None)
    if doc_id in seed_keys:
        best = (1.0, 0, (), None)
    for entity in linked:
        if entity in seed_keys:
            if 1.0 > best[0]:
                best = (1.0, 0, (REL_DOCUMENTED_BY,), None)
            continue
        if entity in expanded:
            rel = expanded[entity]["rel"]
            weight = _relation_weight(rel, entity, adjacency)
            score = weight * HOP_DECAY
            if score > best[0]:
                best = (score, 1, (rel,), entity)
    if doc_id in expanded:
        rel = expanded[doc_id]["rel"]
        weight = _relation_weight(rel, doc_id, adjacency)
        score = weight * HOP_DECAY
        if score > best[0]:
            best = (score, 1, (rel,), None)

    path_score, hops, best_rels, transit = best
    if doc_id in seed_keys or linked_set & seed_keys:
        g1: int | None = 0
        direct = G5_DIRECT
    elif hops == 1:
        g1 = 1
        direct = G5_ONE_HOP
    else:
        g1 = None
        direct = 0.0
    n_seeds_linked = len(linked_set & seed_keys) + (1 if doc_id in seed_keys else 0)

    # G4 entity-type match / mismatch. The real label comes from the
    # live adjacency (Neo4j node labels) or the expansion map when
    # available; the key-prefix inference (``_node_type``) is only the
    # fallback for payload-linked nodes the graph never saw.
    def _linked_type(key: str) -> str:
        real = (adjacency.get(key) or {}).get("type") or (expanded.get(key) or {}).get("type")
        return real if real else _node_type(key)

    doc_comps = {k for k in linked_set if _linked_type(k) == ENTITY_COMPONENT}
    doc_assets = {k for k in linked_set if _linked_type(k) == ENTITY_ASSET}
    if seed_comps:
        if doc_comps & seed_comps:
            g4 = 1
        elif doc_comps:
            g4 = -1
        else:
            g4 = 0
    elif seed_assets:
        if doc_assets & seed_assets:
            g4 = 1
        elif doc_assets:
            g4 = -1
        else:
            g4 = 0
    else:
        g4 = 0

    # G8 hub value: only a Building / generic Document transit node
    # counts — a Component/Asset transit is structural, not a hub.
    hub = 0.0
    if transit is not None:
        transit_type = adjacency.get(transit, {}).get("type")
        if transit_type in HUB_TRANSIT_TYPES:
            hub = round(math.log1p(node_degree(adjacency, transit)), TRACE_SCORE_PRECISION)

    return {
        "g1_min_hops": g1,
        "g2_path_score": round(path_score, TRACE_SCORE_PRECISION),
        "g4_type_match": g4,
        "g5_direct": direct,
        "g5_n_seeds_linked": n_seeds_linked,
        "best_path_rels": list(best_rels),
        "g6_coverage": seed_coverage(doc_id, seeds, adjacency),
        "g7_ppr": round(float((ppr_scores or {}).get(doc_id, 0.0)), 6),
        "g8_hub": hub,
        "g8_transit_key": transit,
    }


def graph_score(features: dict) -> float:
    """Path-term graph_score from G1/G2/G4/G5 — the exact formula."""
    g1 = features.get("g1_min_hops")
    hop_adj = (
        GRAPH_PATH_HOP_ADJ
        if g1 == 0
        else (0.0 if g1 == 1 else -GRAPH_PATH_HOP_ADJ)
    )
    extra_seeds = min(
        max(features.get("g5_n_seeds_linked", 0) - 1, 0), GRAPH_PATH_SEED_BONUS_CAP
    )
    score = (
        features.get("g2_path_score", 0.0)
        + GRAPH_PATH_W_G4 * features.get("g4_type_match", 0)
        + GRAPH_PATH_W_G5 * (features.get("g5_direct", 0.0) - 0.5)
        + hop_adj
        + GRAPH_PATH_SEED_BONUS * extra_seeds
    )
    return round(
        max(GRAPH_PATH_SCORE_MIN, min(GRAPH_PATH_SCORE_MAX, score)),
        TRACE_SCORE_PRECISION,
    )


def _minmax_log(values: list[float]) -> list[float]:
    """``log1p`` then min-max to [0, 1]; all-equal input -> all zeros."""
    logs = [math.log1p(max(v, 0.0)) for v in values]
    lo, hi = min(logs), max(logs)
    if hi == lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in logs]


def graph_scores(
    feature_rows: list[dict],
    *,
    w_ppr: float = W_PPR,
    w_path: float = W_PATH,
    w_coverage: float = W_COVERAGE,
    hub_lambda: float = HUB_LAMBDA,
) -> list[float]:
    """The locked full graph_score formula (§4.7)."""
    if not feature_rows:
        return []
    path_terms = [
        graph_score(row) - hub_lambda * float(row.get("g8_hub", 0.0))
        for row in feature_rows
    ]
    path_z = zscores(path_terms)
    ppr_norm = _minmax_log([float(row.get("g7_ppr", 0.0)) for row in feature_rows])
    return [
        round(
            w_ppr * pp + w_path * pz + w_coverage * float(row.get("g6_coverage", 0.0)),
            TRACE_SCORE_PRECISION,
        )
        for pp, pz, row in zip(ppr_norm, path_z, feature_rows)
    ]
