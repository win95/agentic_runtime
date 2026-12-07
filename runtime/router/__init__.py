"""Fast pre-worker router (harness-general, skill-driven).

One LangGraph, four nodes: ``understand → (fast_answer | hold |
execute)``. The router answers simple turns without opening an
execution and merges multi-turn requests into one execution. It is
opt-in per mission (``harness.router.enabled``) and fail-open: any
router failure falls back to the direct enqueue path.
"""

from runtime.router.graph import (
    RouterDeps,
    RouterState,
    build_router_graph,
    initial_state,
    invoke_router_graph_sync,
)

__all__ = [
    "RouterDeps",
    "RouterState",
    "build_router_graph",
    "initial_state",
    "invoke_router_graph_sync",
]
