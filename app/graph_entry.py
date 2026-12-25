"""``langgraph dev`` entry: the mission graph with the runtime ports installed."""

from __future__ import annotations

from app.runtime_ports import install_runtime_ports

install_runtime_ports()

from runtime.mission_graph import mission_graph  # noqa: E402

__all__ = ["mission_graph"]
