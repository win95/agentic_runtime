"""Session -> OpenSandbox mapping: one sandbox per session."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.repositories.async_sandbox_repository import (
    AsyncSessionSandboxRepository,
)
from app.services._sync_compat import run_sync_service
from infra.config import settings as _default_settings
from infra.models.session import SessionSandbox
from runtime.sandbox.opensandbox_backend import OpenSandboxBackend

logger = logging.getLogger(__name__)

_SANDBOX_DISABLED_LOGGED = False


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _touch(row: SessionSandbox) -> None:
    row.last_used_at = _now()


def _handle_id(handle) -> str | None:
    # The SDK stores the server-side id as ``.id`` on the handle.
    return getattr(handle, "id", None) or getattr(handle, "sandbox_id", None)


def _sandbox_ttl_seconds(cfg) -> int:
    return max(1, int(getattr(cfg, "sandbox_idle_ttl_seconds", 3600) or 3600))


def _command_timeout_seconds(mission_id: str | None, execution_config: dict | None) -> int:
    from runtime.harness.registry import effective_harness

    harness = effective_harness(mission_id, execution_config)
    return max(1, int(harness.sandbox.command_timeout_seconds or 90))


async def _update_recreated_row_async(
    db: AsyncSession, *, session_id: str, sandbox_id: str
) -> bool:
    """Point the session's row at a recreated sandbox (fresh session)."""
    row = await AsyncSessionSandboxRepository(db).get(session_id)
    if row is None:
        return False
    row.sandbox_id = sandbox_id
    row.status = "active"
    _touch(row)
    await db.commit()
    return True


def _make_recreate_callback(
    *,
    session_id: str,
    agent_id: str | None,
    mission_id: str | None,
    settings,
    client,
):
    def _recreate() -> tuple[object, str] | None:
        try:
            handle = client.create(
                settings.sandbox_image,
                timeout_seconds=_sandbox_ttl_seconds(settings),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not recreate sandbox for %s: %s", session_id, exc)
            return None
        sandbox_id = _handle_id(handle)
        if not sandbox_id:
            return None
        try:
            updated = run_sync_service(
                _update_recreated_row_async,
                None,  # no caller session — the row is re-read, not returned
                session_id=session_id,
                sandbox_id=sandbox_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not record recreated sandbox for %s: %s", session_id, exc
            )
            return None
        if not updated:
            logger.warning(
                "Could not record recreated sandbox for %s: row gone", session_id
            )
            return None
        return handle, sandbox_id

    return _recreate


def _attach_backend(
    handle,
    sandbox_id: str,
    *,
    mission_id: str | None,
    execution_config: dict | None,
    recreate_callback,
) -> OpenSandboxBackend:
    from runtime.harness.registry import effective_harness
    from runtime.sandbox.opensandbox_backend import (
        OpenSandboxBackend,
        bootstrap_sandbox_workspace,
    )

    harness = effective_harness(mission_id, execution_config)
    backend = OpenSandboxBackend(
        handle,
        sandbox_id,
        command_timeout_seconds=harness.sandbox.command_timeout_seconds,
        command_timeout_max_seconds=harness.sandbox.command_timeout_max_seconds,
        recreate_callback=recreate_callback,
    )
    bootstrap_sandbox_workspace(backend)
    return backend


async def resolve_session_sandbox_async(
    db: AsyncSession,
    *,
    session_id: str,
    agent_id: str | None,
    mission_id: str | None,
    execution_config: dict | None = None,
    settings=None,
    client=None,
) -> OpenSandboxBackend | None:
    """Backend for ``session_id``'s sandbox, or None when sandboxes"""
    cfg = settings if settings is not None else _default_settings
    global _SANDBOX_DISABLED_LOGGED
    if not cfg.sandbox_enabled:
        if not _SANDBOX_DISABLED_LOGGED:
            logger.warning(
                "Sandbox disabled (SANDBOX_ENABLED=false); sessions fall back "
                "to the in-memory file backend"
            )
            _SANDBOX_DISABLED_LOGGED = True
        else:
            logger.debug(
                "Sandbox disabled; session %s uses in-memory backend", session_id
            )
        return None
    if not cfg.sandbox_api_key:
        logger.warning(
            "Sandbox unavailable: SANDBOX_API_KEY is empty; session %s uses "
            "in-memory backend",
            session_id,
        )
        return None
    from runtime.sandbox.provider import default_client

    client = client if client is not None else default_client(cfg)

    ttl = _sandbox_ttl_seconds(cfg)
    row = await AsyncSessionSandboxRepository(db).get(session_id)
    if row is not None and row.status == "active":
        try:
            handle = client.connect(row.sandbox_id)
            client.renew(handle, ttl)
        except Exception as exc:  # noqa: BLE001 — dead sandbox: replace it
            text = str(exc).upper()
            if "SANDBOX_NOT_FOUND" in text or "DOCKER::SANDBOX_NOT_FOUND" in text:
                logger.info(
                    "Sandbox %s for session %s expired; creating a new one",
                    row.sandbox_id,
                    session_id,
                )
            else:
                logger.warning(
                    "Sandbox %s for session %s unreachable (%s); creating a new one",
                    row.sandbox_id,
                    session_id,
                    exc,
                )
        else:
            _touch(row)
            await db.commit()
            recreate = _make_recreate_callback(
                session_id=session_id,
                agent_id=agent_id,
                mission_id=mission_id,
                settings=cfg,
                client=client,
            )
            return _attach_backend(
                handle,
                row.sandbox_id,
                mission_id=mission_id,
                execution_config=execution_config,
                recreate_callback=recreate,
            )

    # No usable sandbox: create one (fresh row, or replace the dead one).
    try:
        handle = client.create(cfg.sandbox_image, timeout_seconds=ttl)
    except Exception as exc:  # noqa: BLE001 — server down: no sandbox
        logger.warning("Could not create sandbox for session %s: %s", session_id, exc)
        return None
    sandbox_id = _handle_id(handle)
    if not sandbox_id:
        logger.warning("Sandbox create returned a handle with no id")
        return None
    if row is None:
        row = SessionSandbox(
            session_id=session_id,
            sandbox_id=sandbox_id,
            agent_id=agent_id,
            mission_id=mission_id,
            status="active",
            image=cfg.sandbox_image,
        )
        AsyncSessionSandboxRepository(db).add(row)
    else:
        row.sandbox_id = sandbox_id
        row.agent_id = agent_id
        row.mission_id = mission_id
        row.status = "active"
        row.image = cfg.sandbox_image
    _touch(row)
    await db.commit()
    recreate = _make_recreate_callback(
        session_id=session_id,
        agent_id=agent_id,
        mission_id=mission_id,
        settings=cfg,
        client=client,
    )
    return _attach_backend(
        handle,
        sandbox_id,
        mission_id=mission_id,
        execution_config=execution_config,
        recreate_callback=recreate,
    )


def resolve_session_sandbox(
    db: Session,
    *,
    session_id: str,
    agent_id: str | None,
    mission_id: str | None,
    execution_config: dict | None = None,
    settings=None,
    client=None,
) -> OpenSandboxBackend | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        resolve_session_sandbox_async, db,
        session_id=session_id,
        agent_id=agent_id,
        mission_id=mission_id,
        execution_config=execution_config,
        settings=settings,
        client=client,
    )


async def destroy_session_sandbox_async(
    db: AsyncSession,
    session_id: str,
    *,
    settings=None,
    client=None,
) -> bool:
    """Destroy ``session_id``'s sandbox and mark the row destroyed."""
    cfg = settings if settings is not None else _default_settings
    row = await AsyncSessionSandboxRepository(db).get(session_id)
    if row is None or row.status != "active":
        return False
    from runtime.sandbox.provider import default_client

    client = client if client is not None else default_client(cfg)
    try:
        handle = client.connect(row.sandbox_id)
    except Exception as exc:  # noqa: BLE001 — already gone server-side
        logger.warning(
            "Sandbox %s for session %s already unreachable (%s); marking destroyed",
            row.sandbox_id, session_id, exc,
        )
    else:
        try:
            client.destroy(handle)
        except Exception as exc:  # noqa: BLE001 — keep active, retry later
            logger.warning(
                "Could not destroy sandbox %s for session %s: %s",
                row.sandbox_id, session_id, exc,
            )
            return False
    row.status = "destroyed"
    _touch(row)
    await db.commit()
    return True


def destroy_session_sandbox(
    db: Session,
    session_id: str,
    *,
    settings=None,
    client=None,
) -> bool:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        destroy_session_sandbox_async, db,
        session_id,
        settings=settings,
        client=client,
    )


async def reap_idle_sandboxes_async(
    db: AsyncSession,
    *,
    settings=None,
    client=None,
) -> dict:
    """Destroy sandboxes idle longer than ``sandbox_idle_ttl_seconds``."""
    cfg = settings if settings is not None else _default_settings
    cutoff = _now() - timedelta(seconds=cfg.sandbox_idle_ttl_seconds)
    rows = await AsyncSessionSandboxRepository(db).list_idle_active(cutoff)
    destroyed = 0
    failed: list[str] = []
    for row in rows:
        if await destroy_session_sandbox_async(
            db, row.session_id, settings=cfg, client=client
        ):
            destroyed += 1
        else:
            failed.append(row.sandbox_id)
    return {"checked": len(rows), "destroyed": destroyed, "failed": failed}


def reap_idle_sandboxes(
    db: Session,
    *,
    settings=None,
    client=None,
) -> dict:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        reap_idle_sandboxes_async, db, settings=settings, client=client
    )
