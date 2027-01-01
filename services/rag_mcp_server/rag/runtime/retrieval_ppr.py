"""Personalized PageRank over the candidate subgraph — the G7 feature"""

from __future__ import annotations

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.rag.runtime.retrieval_weights import DEFAULT_SEED_CONFIDENCE

# Restart probability (see module docstring): 0.5 restarts to the
# seeds, 0.5 follows an edge — the HippoRAG convention. Ops values
# live in app/config.py; the names below are aliases so existing
# imports keep working.
RESTART_PROB = settings.retrieval_ppr_restart_prob
DEFAULT_MAX_ITER = settings.retrieval_ppr_max_iter
DEFAULT_TOL = settings.retrieval_ppr_tol


def seed_specificity(seeds: list[dict], doc_counts: dict[str, int]) -> dict[str, float]:
    """Specificity per seed key: ``1 / max(1, docs containing the seed)``."""
    return {
        s["key"]: 1.0 / max(1, int(doc_counts.get(s["key"], 0)))
        for s in seeds
    }


def personalized_pagerank(
    adjacency: dict,
    seeds: list[dict],
    *,
    restart_prob: float = RESTART_PROB,
    seed_weights: dict[str, float] | None = None,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> dict[str, float]:
    """PPR over ``adjacency``, seeded on ``seeds``."""
    from services.rag_mcp_server.rag.runtime.retrieval_graph import _relation_weight

    nodes = sorted(adjacency)
    scores = {node: 0.0 for node in nodes}
    personalization = {node: 0.0 for node in nodes}
    total = 0.0
    for seed in seeds:
        key = seed["key"]
        if key not in personalization:
            continue
        weight = (
            seed_weights[key]
            if seed_weights is not None and key in seed_weights
            else float(seed.get("confidence", DEFAULT_SEED_CONFIDENCE))
        )
        personalization[key] += weight
        total += weight
    if total == 0:
        return scores
    personalization = {node: value / total for node, value in personalization.items()}

    # Row-normalised weighted transitions, in sorted node order.
    transitions: dict[str, dict[str, float]] = {}
    for node in nodes:
        out: dict[str, float] = {}
        for rel, to_key, _to_type in adjacency[node]["neighbors"]:
            out[to_key] = out.get(to_key, 0.0) + _relation_weight(rel, to_key, adjacency)
        weight_sum = sum(out.values())
        transitions[node] = (
            {to_key: w / weight_sum for to_key, w in out.items()} if weight_sum > 0 else {}
        )

    follow_prob = 1.0 - restart_prob
    ranks = dict(personalization)
    for _ in range(max_iter):
        nxt = {node: restart_prob * personalization[node] for node in nodes}
        for node in nodes:
            mass = follow_prob * ranks[node]
            if mass == 0.0:
                continue
            outs = transitions[node]
            if not outs:
                # Dangling node: teleport to the personalization vector.
                for target in nodes:
                    nxt[target] += mass * personalization[target]
            else:
                for target, prob in outs.items():
                    nxt[target] += mass * prob
        delta = sum(abs(nxt[node] - ranks[node]) for node in nodes)
        ranks = nxt
        if delta < tol:
            break
    return ranks
