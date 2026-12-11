"""Agent classes — the shared core (BaseAgent) + per-agent subclasses."""

from runtime.agents.admin import AdminAgent  # noqa: F401 — self-registers on import
from runtime.agents.base import AgentDefinition, BaseAgent
from runtime.agents.lark import LarkAgent  # noqa: F401 — self-registers on import
from runtime.agents.registry import (
    canonical_capability_name,
    register_agent_class,
    register_capability,
    resolve_agent,
    resolve_capability,
)

__all__ = [
    "AdminAgent",
    "AgentDefinition",
    "BaseAgent",
    "LarkAgent",
    "canonical_capability_name",
    "register_agent_class",
    "register_capability",
    "resolve_agent",
    "resolve_capability",
]
