"""Phase 4 — decomposition along graph paths (Query Understanding)."""

from __future__ import annotations

from services.rag_mcp_server.rag.runtime.retrieval_expansion import (
    acall_generator,
    build_live_decomposition_generator,
    build_live_decomposition_generator_async,
    detect_multi_part,
    stub_decompose_question,
)
from services.rag_mcp_server.rag.runtime.retrieval_graph import gazetteer_seeds

__all__ = [
    "decompose_question",
    "detect_multi_part",
    "relatedness_verdict",
    "stub_decompose_question",
]

# BFS distance at or below which two seed sets count as related:
# distance 0 = shared seed, 1 = adjacent seeds, 2 = one node within
# 1 hop of both seeds' sets.
RELATED_MAX_DISTANCE = 2



def _undirected_neighbours(adjacency: dict, node: str) -> set[str]:
    """Neighbours of ``node`` on the undirected graph."""
    neighbours = {
        to_key
        for _rel, to_key, _to_type in adjacency.get(node, {}).get("neighbors", [])
    }
    for other, entry in adjacency.items():
        if other == node:
            continue
        if any(to_key == node for _rel, to_key, _t in entry.get("neighbors", [])):
            neighbours.add(other)
    return neighbours


def _bfs_distance(adjacency: dict, start: str, targets: set[str]) -> int | None:
    """Shortest undirected hop distance from ``start`` to any target."""
    if start in targets:
        return 0
    seen = {start}
    frontier = {start}
    distance = 0
    while frontier:
        distance += 1
        nxt: set[str] = set()
        for node in frontier:
            for neighbour in _undirected_neighbours(adjacency, node):
                if neighbour in targets:
                    return distance
                if neighbour not in seen:
                    seen.add(neighbour)
                    nxt.add(neighbour)
        frontier = nxt
    return None


def _closed_one_hop(adjacency: dict, seeds: list[str]) -> set[str]:
    """A seed set plus every node within 1 hop of any of its seeds."""
    closed = set(seeds)
    for seed in seeds:
        closed |= _undirected_neighbours(adjacency, seed)
    return closed



def relatedness_verdict(seed_sets: list[list[str]], adjacency: dict | None = None) -> dict:
    """RELATED / INDEPENDENT verdict for a list of per-part seed sets."""
    if adjacency is None:
        raise ValueError(
            "relatedness_verdict requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    seeded = [list(seeds) for seeds in seed_sets if seeds]
    if len(seeded) < 2:
        return {"related": None, "shared_nodes": [], "min_distance": None}
    related = False
    shared: set[str] = set()
    min_distance: int | None = None
    for i, left in enumerate(seeded):
        for right in seeded[i + 1:]:
            left_set, right_set = set(left), set(right)
            distance = min(
                (
                    d
                    for d in (
                        _bfs_distance(adjacency, seed, right_set) for seed in left_set
                    )
                    if d is not None
                ),
                default=None,
            )
            if distance is not None and (
                min_distance is None or distance < min_distance
            ):
                min_distance = distance
            if distance is not None and distance <= RELATED_MAX_DISTANCE:
                related = True
                shared |= _closed_one_hop(adjacency, left) & _closed_one_hop(
                    adjacency, right
                )
    return {
        "related": related,
        "shared_nodes": sorted(shared),
        "min_distance": min_distance,
    }



def decompose_question(
    question: str,
    *,
    decomposition_generator=None,
    adjacency: dict | None = None,
) -> dict:
    """Decompose one question and judge whether its parts are related."""
    if adjacency is None:
        raise ValueError(
            "decompose_question requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    detection = detect_multi_part(question)
    if not detection["is_multi_part"]:
        return {
            "is_multi_part": False,
            "reasons": detection["reasons"],
            "related": None,
            "shared_nodes": [],
            "sub_questions": [],
        }
    generator = decomposition_generator or build_live_decomposition_generator()
    raw_parts = list(generator(question) or [])
    parts = []
    for part in raw_parts:
        part = (part or "").strip()
        if part and part not in parts:
            parts.append(part)
    if len(parts) == 1 and parts[0].strip().lower() == (question or "").strip().lower():
        # Generator says single-part (or cannot split this wording):
        # "no decomposition", not a one-element split.
        return {
            "is_multi_part": True,
            "reasons": detection["reasons"],
            "related": None,
            "shared_nodes": [],
            "sub_questions": [],
        }
    sub_questions = [
        {
            "text": part,
            "linked_nodes": [seed["key"] for seed in gazetteer_seeds(part)],
        }
        for part in parts
    ]
    verdict = relatedness_verdict(
        [sub["linked_nodes"] for sub in sub_questions], adjacency
    )
    return {
        "is_multi_part": True,
        "reasons": detection["reasons"],
        "related": verdict["related"],
        "shared_nodes": verdict["shared_nodes"],
        "sub_questions": sub_questions,
    }


async def adecompose_question(
    question: str,
    *,
    decomposition_generator=None,
    adjacency: dict | None = None,
) -> dict:
    """Async twin of :func:`decompose_question` (Phase F, R9a)."""
    if adjacency is None:
        raise ValueError(
            "decompose_question requires 'adjacency' (the live graph "
            "adjacency); no default adjacency exists."
        )
    detection = detect_multi_part(question)
    if not detection["is_multi_part"]:
        return {
            "is_multi_part": False,
            "reasons": detection["reasons"],
            "related": None,
            "shared_nodes": [],
            "sub_questions": [],
        }
    generator = decomposition_generator or build_live_decomposition_generator_async()
    raw_parts = list(await acall_generator(generator, question) or [])
    parts = []
    for part in raw_parts:
        part = (part or "").strip()
        if part and part not in parts:
            parts.append(part)
    if len(parts) == 1 and parts[0].strip().lower() == (question or "").strip().lower():
        return {
            "is_multi_part": True,
            "reasons": detection["reasons"],
            "related": None,
            "shared_nodes": [],
            "sub_questions": [],
        }
    sub_questions = [
        {
            "text": part,
            "linked_nodes": [seed["key"] for seed in gazetteer_seeds(part)],
        }
        for part in parts
    ]
    verdict = relatedness_verdict(
        [sub["linked_nodes"] for sub in sub_questions], adjacency
    )
    return {
        "is_multi_part": True,
        "reasons": detection["reasons"],
        "related": verdict["related"],
        "shared_nodes": verdict["shared_nodes"],
        "sub_questions": sub_questions,
    }
