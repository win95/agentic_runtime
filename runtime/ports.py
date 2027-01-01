"""Platform services the runtime calls, installed by the host app.

The runtime never imports ``app``: dependencies point one way,
``app -> runtime -> infra``. Where the runtime needs platform business
logic (agent versions, mission runtimes, sessions, permissions,
sandboxes, executions, the router flush task), the host installs it
here once at startup (``app/runtime_ports.py::install_runtime_ports``)
and runtime code reaches it through the accessors below.

A port holds the installed object itself (for services: the module), so
attributes are looked up at call time and monkeypatching a service
function still takes effect. An accessor called before installation
raises :class:`PortNotInstalled`; most call sites are best-effort and
log it like any other store failure.
"""

from __future__ import annotations

from typing import Any

_PORTS = (
    "agent_versions",
    "executions",
    "missions",
    "mission_runtimes",
    "permissions",
    "sandboxes",
    "sessions",
    "schedule_router_flush",
)

_installed: dict[str, Any] = {}


class PortNotInstalled(RuntimeError):
    """A runtime port was used before the host installed it."""


def install(**ports: Any) -> None:
    """Install (or replace) ports by name. Unknown names are refused."""
    unknown = sorted(set(ports) - set(_PORTS))
    if unknown:
        raise ValueError(f"Unknown runtime port(s): {unknown}; known: {list(_PORTS)}")
    _installed.update(ports)


def is_installed() -> bool:
    """True when every port is installed."""
    return all(name in _installed for name in _PORTS)


def _get(name: str) -> Any:
    try:
        return _installed[name]
    except KeyError:
        raise PortNotInstalled(
            f"Runtime port {name!r} is not installed: the host must call "
            "app.runtime_ports.install_runtime_ports() at startup"
        ) from None


def agent_versions():
    """get_active_version[_async], get_version_async, compute_tool_manifest."""
    return _get("agent_versions")


def executions():
    """create_execution[_async]."""
    return _get("executions")


def missions():
    """list_missions, check_permission[_async]."""
    return _get("missions")


def mission_runtimes():
    """The mission-runtime row and todo operations."""
    return _get("mission_runtimes")


def permissions():
    """check_permission[_async]."""
    return _get("permissions")


def sandboxes():
    """resolve_session_sandbox_async."""
    return _get("sandboxes")


def sessions():
    """load_session_history[_async]."""
    return _get("sessions")


def schedule_router_flush(
    mission_id: str, session_id: str, user_id: str | None, countdown: int
) -> None:
    """Queue the router's held-turn flush after ``countdown`` seconds."""
    _get("schedule_router_flush")(mission_id, session_id, user_id, countdown)
