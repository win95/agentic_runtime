"""Errors the router endpoint and flush task map to HTTP/task outcomes."""

from __future__ import annotations


class RouterError(Exception):
    """Base router failure (fail-open: the caller enqueues instead)."""


class RouterValidationError(RouterError):
    """``create_execution`` rejected the merged input (Layer-1 problems).

    Not transient — retrying the same input fails the same way.
    """

    def __init__(self, problems: list[str]):
        super().__init__(f"Invalid execution input: {problems}")
        self.problems = problems


class RouterDispatchError(RouterError):
    """``create_execution`` raised (usually the broker is down).

    Transient — the caller may retry / the frame returns 500.
    """
