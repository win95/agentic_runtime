"""Hook registry — register handlers per event, dispatch them in order."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from runtime.hooks.events import HookContext, HookDecision, HookEvent

logger = logging.getLogger(__name__)

# Handler: (context) -> decision or None ("no opinion").
HookHandler = Callable[[HookContext], HookDecision | None]


def _matcher_matches(matcher: str | None, tool_name: str) -> bool:
    """True when a Hooks v2 style matcher selects this tool call:"""
    if not matcher or matcher == "*":
        return True
    if matcher == tool_name:
        return True
    try:
        return re.search(matcher, tool_name) is not None
    except re.error:
        return False


class HookRegistry:
    """Per-run registry: handlers are registered once, dispatched many"""

    def __init__(self) -> None:
        self._handlers: dict[HookEvent, list[tuple[str | None, HookHandler, str]]] = {}

    def register(
        self,
        event: HookEvent,
        handler: HookHandler,
        matcher: str | None = None,
        name: str = "",
    ) -> None:
        self._handlers.setdefault(event, []).append((matcher, handler, name))

    def handler_names(self) -> list[str]:
        """Names of all registered handlers (registration order)."""
        names: list[str] = []
        for entries in self._handlers.values():
            for _, _, name in entries:
                if name and name not in names:
                    names.append(name)
        return names

    def with_only(self, names: list[str]) -> HookRegistry:
        """A new registry keeping only handlers whose name is listed."""
        wanted = set(names)
        narrowed = HookRegistry()
        for event, entries in self._handlers.items():
            for matcher, handler, name in entries:
                if name in wanted:
                    narrowed.register(event, handler, matcher, name)
        return narrowed

    def dispatch(self, event: HookEvent, context: HookContext) -> list[HookDecision]:
        """Run every matching handler for ``event``; never raises."""
        decisions: list[HookDecision] = []
        # Stamp the event on the context so handlers (e.g. the audit
        # hook, which serves five events) can tell which one fired.
        context.data["event_name"] = event.value
        for matcher, handler, name in self._handlers.get(event, []):
            if event in (
                HookEvent.PRE_TOOL_USE,
                HookEvent.POST_TOOL_USE,
                HookEvent.POST_TOOL_USE_FAILURE,
            ) and not _matcher_matches(matcher, context.tool_name):
                continue
            try:
                decision = handler(context)
            except Exception as exc:  # noqa: BLE001 — a hook never fails a run
                logger.warning("Hook %r for %s raised, skipping: %s", name, event, exc)
                continue
            if decision is not None:
                decisions.append(decision)
        return decisions

    async def adispatch(
        self, event: HookEvent, context: HookContext
    ) -> list[HookDecision]:
        """Async twin of :meth:`dispatch` (Phase D, R4a)."""
        decisions: list[HookDecision] = []
        context.data["event_name"] = event.value
        for matcher, handler, name in self._handlers.get(event, []):
            if event in (
                HookEvent.PRE_TOOL_USE,
                HookEvent.POST_TOOL_USE,
                HookEvent.POST_TOOL_USE_FAILURE,
            ) and not _matcher_matches(matcher, context.tool_name):
                continue
            try:
                async_handler = getattr(handler, "_async", None)
                if callable(async_handler):
                    decision = await async_handler(context)
                else:
                    decision = handler(context)
            except Exception as exc:  # noqa: BLE001 — a hook never fails a run
                logger.warning("Hook %r for %s raised, skipping: %s", name, event, exc)
                continue
            if decision is not None:
                decisions.append(decision)
        return decisions


def default_registry() -> HookRegistry:
    """Registry with all built-in handlers (see ``runtime/hooks/builtin.py``)."""
    from runtime.hooks import builtin

    registry = HookRegistry()
    for name, events in builtin.BUILTIN_HOOKS.items():
        for event, handler in events:
            registry.register(event, handler, name=name)
    return registry


def select_hooks(mission: dict) -> list[str]:
    """Hook names active for one mission, deterministically."""
    from runtime.hooks import builtin

    declared = mission.get("hooks") or (mission.get("execution") or {}).get("hooks") or []
    if declared:
        known = set(builtin.BUILTIN_HOOKS)
        selected: list[str] = []
        for name in declared:
            if str(name) not in known:
                logger.warning(
                    "Mission %s declares unknown hook %r; skipping",
                    mission.get("mission_id"),
                    name,
                )
                continue
            selected.append(str(name))
        logger.debug(
            "Hooks for mission %s (declared): %s",
            mission.get("mission_id"),
            selected,
        )
        return selected
    selected = list(builtin.BUILTIN_HOOKS)
    logger.debug(
        "Hooks for mission %s (default, all built-ins): %s",
        mission.get("mission_id"),
        selected,
    )
    return selected
