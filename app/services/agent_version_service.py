"""Agent versioning (Option C) — one immutable snapshot per agent config.

An agent's behaviour is decided by four things: the system prompt, the
model/temperature, the allowed tool list, and the tools themselves
(name, description, schema, permission). An :class:`AgentVersion`
pins all four in one row, so a run is reproducible from
(prompt version + code + toolset) instead of from the prompt alone.

Rules:
- Rows are never edited in place. Any change creates a new version.
- Only one version per agent is active; the runtime uses the active
  one, and rollback is activating an older version.
- Creating a version whose snapshot is identical to the active one is
  a no-op (returns the active version, ``created=False``).
- The tool manifest covers the built-in tools (fault + admin). MCP
  tools are environment-dependent (they need a configured MCP server)
  and are NOT in the manifest; the runtime still filters them by the
  version's allowed_tools.
- ``git_sha`` and ``prompt_registry_version`` are best-effort metadata
  (NULL outside a git checkout / without a reachable MLflow server).
  The pinned ``prompt_text`` is what the runtime uses, so a version
  stays reproducible even when MLflow is down.

Phase 5b (D1b): the DB implementations are async (``<name>_async``,
``AsyncSession`` + Phase 5a async repositories); every public DB
function keeps its sync name + signature as a sync-compat wrapper
around the async implementation (see ``app.services.mission_service``
for the shim contract). The snapshot helpers (``compute_tool_manifest``,
``snapshot_agent_config``, ``_git_sha``, ``_mlflow_prompt_version``)
are pure/sync and stay sync.

D5 documented exception: this module imports ``runtime.tools``
(``registry`` for the tool manifest, ``admin_tools`` to register the
built-ins) — the app -> runtime imports are allowed (the tool
registry lives in ``runtime/``). No NEW cross-boundary imports were
added in Phase 5b.

D5 (infra, Phase 6): ``_mlflow_prompt_version`` also lazy-imports
``infra.mlflow_setup`` (``is_mlflow_tracing_enabled``) — allowed
exception, not ported: it is a metadata-only probe (best-effort,
never blocks versioning, swallowed on any failure), and duplicating
the enabled-check in ``app/`` would drift from the single setup
module every entrypoint shares. No NEW ``infra`` imports were added
in Phase 6.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.mission import Agent, AgentVersion
from app.repositories.async_agent_repository import (
    AsyncAgentRepository,
    AsyncAgentVersionRepository,
)
from app.services._sync_compat import run_sync_service

logger = logging.getLogger(__name__)


class AgentNotFoundError(ValueError):
    pass


class AgentVersionNotFoundError(ValueError):
    pass


def _ensure_tools_registered() -> None:
    # Importing the tool modules registers them. Idempotent.
    import runtime.tools.admin_tools  # noqa: F401


def _tool_input_schema(entry) -> dict:
    """JSON schema for a tool's args, when obtainable (best-effort)."""
    try:
        args_schema = getattr(entry.tool, "args_schema", None)
        if args_schema is not None:
            return args_schema.model_json_schema()
    except Exception:  # noqa: BLE001 — schema is metadata, not load-bearing
        pass
    return {}


def compute_tool_manifest() -> tuple[list[dict], str]:
    """The built-in toolset as a sorted manifest + its SHA-256.

    One entry per tool: name, description, capability, permission,
    input schema, implementation, timeout, retry count, read_only.
    The hash is over canonical JSON (sorted keys, stable separators),
    so the same toolset always hashes the same.
    """
    _ensure_tools_registered()
    from runtime.tools.registry import registry

    manifest = []
    for entry in registry.list():
        # MCP tools are environment-dependent and are NOT part of the
        # pinned built-in manifest (see module docstring). They are
        # registered into the same global registry by load_mcp_tools()
        # on the first run in a long-lived worker; including them here
        # would make every later run report false tool-manifest drift.
        if entry.permission == "mcp":
            continue
        manifest.append({
            "name": entry.name,
            "description": entry.description,
            "capability": entry.capability,
            "permission": entry.permission,
            "input_schema": _tool_input_schema(entry),
            "implementation": entry.implementation,
            "timeout_seconds": entry.timeout_seconds,
            "retry_count": entry.retry_count,
            "read_only": entry.read_only,
        })
    manifest.sort(key=lambda e: e["name"])
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return manifest, digest


def _git_sha() -> str | None:
    """Current HEAD SHA of the repo checkout (None outside git)."""
    try:
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, timeout=5,
        )
        sha = out.stdout.strip()
        return sha or None
    except Exception:  # noqa: BLE001 — metadata only
        return None


def _mlflow_prompt_version(prompt_name: str) -> int | None:
    """Version number of prompts:/<name>@production (None when unknown)."""
    try:
        from infra.mlflow_setup import is_mlflow_tracing_enabled

        if not is_mlflow_tracing_enabled():
            return None
        import mlflow.genai as genai

        version = genai.load_prompt(f"prompts:/{prompt_name}@production")
        return int(version.version) if version is not None else None
    except Exception:  # noqa: BLE001 — metadata only, never blocks versioning
        return None


def snapshot_agent_config(agent: Agent, *,
                          prompt_text: str | None = None,
                          record_mlflow_version: bool = False) -> dict:
    """Capture everything that decides this agent's behaviour, as a dict."""
    manifest, digest = compute_tool_manifest()
    return {
        "prompt_text": prompt_text if prompt_text is not None else agent.system_prompt,
        "prompt_registry_version": (
            _mlflow_prompt_version(agent.id) if record_mlflow_version else None
        ),
        "provider": agent.provider,
        "model": agent.model,
        "temperature": agent.temperature,
        "allowed_tools": list(agent.allowed_tools or []),
        "session_history": (
            dict(agent.session_history) if agent.session_history else None
        ),
        "tool_manifest": manifest,
        "manifest_sha256": digest,
        "git_sha": _git_sha(),
    }


def _snapshots_equal(a: dict, b: AgentVersion) -> bool:
    return (
        a["prompt_text"] == b.prompt_text
        and a["provider"] == b.provider
        and a["model"] == b.model
        and a["temperature"] == b.temperature
        and sorted(a["allowed_tools"]) == sorted(b.allowed_tools or [])
        and (a.get("session_history") or None) == (b.session_history or None)
        and a["manifest_sha256"] == b.manifest_sha256
    )


async def get_active_version_async(
    db: AsyncSession, agent_id: str
) -> AgentVersion | None:
    return await AsyncAgentVersionRepository(db).get_active(agent_id)


def get_active_version(db: Session, agent_id: str) -> AgentVersion | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_active_version_async, db, agent_id)


async def get_version_async(
    db: AsyncSession, agent_id: str, version: int
) -> AgentVersion | None:
    return await AsyncAgentVersionRepository(db).get_version(agent_id, version)


def get_version(db: Session, agent_id: str, version: int) -> AgentVersion | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_version_async, db, agent_id, version)


async def list_versions_async(
    db: AsyncSession, agent_id: str
) -> list[AgentVersion]:
    return await AsyncAgentVersionRepository(db).list_versions(agent_id)


def list_versions(db: Session, agent_id: str) -> list[AgentVersion]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_versions_async, db, agent_id)


async def create_version_async(
    db: AsyncSession, agent_id: str, *, source: str = "seed",
    activate: bool = True, prompt_text: str | None = None,
    record_mlflow_version: bool = False,
) -> tuple[AgentVersion, bool]:
    """Snapshot the agent's current config as a new version.

    Returns ``(version, created)`` — ``created`` is False when the
    snapshot is identical to the active version (idempotent no-op).
    """
    agent = await AsyncAgentRepository(db).get(agent_id)
    if agent is None:
        raise AgentNotFoundError(f"Agent {agent_id!r} not found")
    snapshot = snapshot_agent_config(
        agent, prompt_text=prompt_text,
        record_mlflow_version=record_mlflow_version,
    )
    active = await get_active_version_async(db, agent_id)
    if active is not None and _snapshots_equal(snapshot, active):
        return active, False
    max_version = await AsyncAgentVersionRepository(db).max_version_number(agent_id)
    number = (max_version + 1) if max_version is not None else 1
    if activate and active is not None:
        active.is_active = False
    row = AgentVersion(
        id=f"{agent_id}@v{number}",
        agent_id=agent_id,
        version=number,
        source=source,
        is_active=activate,
        **snapshot,
    )
    AsyncAgentVersionRepository(db).add(row)
    await db.commit()
    logger.info("Agent %s: created version v%d (source=%s, active=%s)",
                agent_id, number, source, activate)
    return row, True


def create_version(db: Session, agent_id: str, *, source: str = "seed",
                   activate: bool = True, prompt_text: str | None = None,
                   record_mlflow_version: bool = False
                   ) -> tuple[AgentVersion, bool]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        create_version_async, db,
        agent_id,
        source=source,
        activate=activate,
        prompt_text=prompt_text,
        record_mlflow_version=record_mlflow_version,
    )


async def ensure_version_for_agent_async(
    db: AsyncSession, agent_id: str, *, source: str = "seed"
) -> tuple[AgentVersion, bool]:
    """Create a version only when the agent's config changed since the
    active one (or when no version exists yet). Used by the seed loader
    so re-seeding an unchanged agent creates nothing."""
    return await create_version_async(db, agent_id, source=source, activate=True)


def ensure_version_for_agent(db: Session, agent_id: str, *,
                             source: str = "seed") -> tuple[AgentVersion, bool]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        ensure_version_for_agent_async, db, agent_id, source=source
    )


async def activate_version_async(
    db: AsyncSession, agent_id: str, version: int
) -> AgentVersion:
    """Make an existing version the active one (deploy / rollback)."""
    row = await get_version_async(db, agent_id, version)
    if row is None:
        raise AgentVersionNotFoundError(
            f"Agent {agent_id!r} has no version v{version}"
        )
    active = await get_active_version_async(db, agent_id)
    if active is not None and active.id != row.id:
        active.is_active = False
    row.is_active = True
    await db.commit()
    logger.info("Agent %s: activated version v%d", agent_id, version)
    return row


def activate_version(db: Session, agent_id: str, version: int) -> AgentVersion:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(activate_version_async, db, agent_id, version)
