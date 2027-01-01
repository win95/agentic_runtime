"""OpenSandbox client factory — the only place that touches the SDK."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def build_connection_config(settings):
    """Connection config for the OpenSandbox server from settings."""
    from opensandbox.config.connection_sync import ConnectionConfigSync

    return ConnectionConfigSync(
        domain=settings.sandbox_domain,
        api_key=settings.sandbox_api_key or None,
        use_server_proxy=bool(settings.sandbox_use_server_proxy),
    )


def create_sandbox(image, connection_config, *, timeout_seconds: int):
    """Create a sandbox from ``image`` and return the live handle."""
    from datetime import timedelta

    from opensandbox import SandboxSync

    return SandboxSync.create(
        image=image,
        connection_config=connection_config,
        timeout=timedelta(seconds=max(1, int(timeout_seconds))),
    )


def connect_sandbox(sandbox_id, connection_config):
    """Re-attach to an existing sandbox by id and return the handle."""
    from opensandbox import SandboxSync

    return SandboxSync.connect(sandbox_id, connection_config=connection_config)


def destroy_sandbox(handle) -> None:
    """Destroy the sandbox behind ``handle`` (best-effort for callers)."""
    handle.destroy()


class OpenSandboxClient:
    """Thin wrapper over the SDK classmethods (injectable for tests)."""

    def __init__(self, connection_config):
        self._config = connection_config

    def create(self, image, *, timeout_seconds: int):
        return create_sandbox(
            image, self._config, timeout_seconds=timeout_seconds
        )

    def renew(self, handle, timeout_seconds: int) -> None:
        from datetime import timedelta

        handle.renew(timedelta(seconds=max(1, int(timeout_seconds))))

    def connect(self, sandbox_id):
        return connect_sandbox(sandbox_id, self._config)

    def destroy(self, handle) -> None:
        destroy_sandbox(handle)


def default_client(settings) -> OpenSandboxClient:
    """Client from settings (the production path)."""
    return OpenSandboxClient(build_connection_config(settings))
