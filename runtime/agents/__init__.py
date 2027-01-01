"""Agent classes — the shared core (BaseAgent); subclasses self-register."""

from runtime.agents.base import AgentDefinition, BaseAgent
from runtime.agents.registry import (
    canonical_capability_name,
    register_agent_class,
    register_capability,
    resolve_agent,
    resolve_capability,
)

__all__ = [
    "AgentDefinition",
    "BaseAgent",
    "canonical_capability_name",
    "register_agent_class",
    "register_capability",
    "resolve_agent",
    "resolve_capability",
]
