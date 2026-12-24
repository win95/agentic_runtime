"""The run's AgentVersion: resolve, load the pinned one, model config."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import settings

logger = logging.getLogger(__name__)


async def resolve_agent_version_async(
    agent_id: str,
) -> tuple[object | None, bool, bool]:
    """The active AgentVersion of ``agent_id``: (version, drift, failed).

    ``drift`` is True when the live tool manifest differs from the one
    the version pinned; ``failed`` is True when the store could not be
    read (versus "no active version").
    """
    if not agent_id:
        return None, False, False
    agent_version = None
    try:
        from app.core.db import AsyncSessionLocal
        from app.services import agent_version_service

        _db = AsyncSessionLocal()
        try:
            agent_version = await agent_version_service.get_active_version_async(_db, agent_id)
        finally:
            await _db.close()
    except Exception as exc:  # noqa: BLE001 — versioning never breaks a run
        logger.debug("Could not resolve active agent version for %s: %s", agent_id, exc)
        return None, False, True
    if agent_version is None:
        return None, False, False
    drift = False
    try:
        from app.services import agent_version_service

        _, live_digest = agent_version_service.compute_tool_manifest()
        drift = live_digest != agent_version.manifest_sha256
        if drift:
            logger.warning(
                "Agent %s v%d: live tool manifest drifted from the pinned one",
                agent_id,
                agent_version.version,
            )
    except Exception as exc:  # noqa: BLE001 — drift is advisory
        logger.debug("Could not compute live tool manifest: %s", exc)
    return agent_version, drift, False


def ungated_version_note(agent_id: str, resolution_failed: bool) -> str:
    """Note recorded when a mission runs without the pinned gate."""
    if resolution_failed:
        return (
            f"Agent version could not be resolved for agent '{agent_id}' "
            "(store error) — running without the pinned allowed_tools gate."
        )
    return (
        f"No active AgentVersion for agent '{agent_id}' — running "
        "without the pinned allowed_tools gate (pre-versioning fallback)."
    )


async def _load_version_async(agent_id: str, version: int) -> object | None:
    """One AgentVersion by number, or None when it cannot be read."""
    try:
        from app.core.db import AsyncSessionLocal
        from app.services import agent_version_service

        _db = AsyncSessionLocal()
        try:
            return await agent_version_service.get_version_async(_db, agent_id, version)
        finally:
            await _db.close()
    except Exception as exc:  # noqa: BLE001 — versioning never breaks a run
        logger.debug("Could not load agent version %s v%s: %s", agent_id, version, exc)
        return None


@dataclass
class RunVersion:
    """The version this run executes under (None = no pinned gate)."""

    agent_version: object | None
    drift: bool
    # Set when the run proceeds without the pinned gate.
    note: str | None = None


async def resolve_run_version_async(state: dict, agent_id: str) -> RunVersion:
    """The run's AgentVersion.

    run_mission already resolved the active version for every
    execution and put its number in the state: reuse it by number and
    keep the drift flag it computed. When the node runs without a state
    version (tests, langgraph dev), resolve the active version here.
    Any failure falls back to the pre-versioning behaviour (env model +
    registry prompt, no allowed_tools gate), with a note saying so; the
    caller dedupes it against the state notes run_mission wrote.
    """
    drift = bool(state.get("agent_version_drift"))
    state_version = state.get("agent_version")
    agent_version = None
    if agent_id and state_version is not None:
        agent_version = await _load_version_async(agent_id, state_version)
    if agent_version is not None:
        return RunVersion(agent_version, drift)
    agent_version, drift, failed = await resolve_agent_version_async(agent_id)
    note = None
    if agent_id and agent_version is None:
        note = ungated_version_note(agent_id, failed)
    return RunVersion(agent_version, drift, note)


def version_model_config(agent_version):
    """Settings copy that runs ``agent_version``'s model/temperature.

    The config (not a built model) is passed down so the model is
    constructed inside build_deep_agent, where test doubles replace it.
    ``agent_llm_provider`` selects the per-agent provider path (e.g.
    "anthropic"); ``llm_provider`` itself is never changed here, because
    the resolved API base/key derive from it and flipping it would
    re-point every other agent. getattr: version doubles may not carry
    a provider yet — missing means the global provider.
    """
    return settings.model_copy(
        update={
            "llm_model": agent_version.model,
            "llm_temperature": agent_version.temperature,
            "agent_llm_provider": getattr(agent_version, "provider", "") or "",
        }
    )


async def load_agent_session_limits_async(agent_id: str) -> dict | None:
    """The live agent row's session_history limits (None = use defaults)."""
    if not agent_id:
        return None
    try:
        from app.core.db import AsyncSessionLocal
        from app.repositories.async_agent_repository import AsyncAgentRepository

        _db = AsyncSessionLocal()
        try:
            agent = await AsyncAgentRepository(_db).get(agent_id)
            if agent is None or not agent.session_history:
                return None
            return dict(agent.session_history)
        finally:
            await _db.close()
    except Exception as exc:  # noqa: BLE001 — limits never break a run
        logger.debug("Could not load agent %s session limits: %s", agent_id, exc)
        return None
