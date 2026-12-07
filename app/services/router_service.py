"""Router service — fail-open enqueue fallback for the fast router.

``POST /router/route`` invokes the router graph in-process; when the
graph is disabled, rate-limited, or fails, the turn falls back to a
direct enqueue — the same input ``POST /executions`` would receive.
That fallback lives here so the router only orchestrates; the graph
invocation itself stays in the router (it is inherently a graph call
with its MLflow trace, not a service operation — and tests patch the
trace helpers on the router module).

Error contract (Phase 6): this helper raises domain exceptions
(``DispatchFailedError`` for broker/dispatch failures → 502,
``FallbackInvalidInputError`` for invalid input → 422); the fast
router maps them via ``raise_mapped``. Status codes and detail
strings are byte-identical to the ``HTTPException``s raised before
Phase 6.

Phase 5b: async only (``enqueue_fallback_async``). Its only caller is
the fast router, which awaits it; no test, runtime, worker, seed or
script calls it synchronously, so no sync-compat wrapper is provided
(see ``app.services.mission_service`` for the shim contract — this
module is the exception that proves the rule).
"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DispatchFailedError, FallbackInvalidInputError
from app.services import execution_service

logger = logging.getLogger(__name__)


async def enqueue_fallback_async(
    db: AsyncSession,
    *,
    mission_id: str,
    session_id: str,
    user_id: str | None,
    input_data: dict,
    fallback: str,
) -> dict:
    """Fail-open: enqueue directly, like the frame does today."""
    try:
        execution, problems = await execution_service.create_execution_async(
            db,
            mission_id,
            input_data,
            session_id=session_id,
            user_id=user_id,
        )
    except Exception as exc:  # noqa: BLE001 — broker down etc.
        raise DispatchFailedError(exc) from exc
    if execution is None:
        raise FallbackInvalidInputError(problems)
    # The router trace (LangSmith metadata/tags) carries session_id +
    # mission_id but no execution_id (none exists yet at model-call
    # time) — this log line is what links the router decision to the
    # execution it created.
    logger.info(
        "router fallback mission=%s session=%s execution_id=%s fallback=%s",
        mission_id,
        session_id,
        execution.id,
        fallback,
    )
    return {
        "action": "execute",
        "execution_id": execution.id,
        "fallback": fallback,
    }
