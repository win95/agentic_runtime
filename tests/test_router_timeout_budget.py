"""Router timeout cap stays inside the Lark-frame HTTP budget.

No network, no LLM: these are bounds on the harness schema and the
frame's shared constant (runtime/router_budget.py).
"""

from __future__ import annotations

import pytest

from runtime.harness.schema import RouterHarness
from runtime.router import nodes as router_nodes
from runtime.router import understand
from runtime.router_budget import (
    FRAME_TIMEOUT_SECONDS,
    ROUTE_TIMEOUT_SECONDS_MAX,
    ROUTE_TIMEOUT_SECONDS_MIN,
)
from services.lark_frame import platform


def test_frame_budget_leaves_margin_for_a_five_second_router():
    assert FRAME_TIMEOUT_SECONDS == 7.0
    assert ROUTE_TIMEOUT_SECONDS_MIN == 1
    assert ROUTE_TIMEOUT_SECONDS_MAX == 6
    assert ROUTE_TIMEOUT_SECONDS_MAX == int(FRAME_TIMEOUT_SECONDS) - 1
    # 5s router (the mission default we want) still has ~2s of margin.
    assert FRAME_TIMEOUT_SECONDS - 5 >= 2


def test_platform_timeout_uses_the_shared_frame_budget():
    assert platform._TIMEOUT_SECONDS == FRAME_TIMEOUT_SECONDS


def test_route_timeout_of_five_is_accepted():
    harness = RouterHarness(enabled=True, route_timeout_seconds=5)
    assert harness.route_timeout_seconds == 5


def test_route_timeout_at_the_cap_is_accepted():
    harness = RouterHarness(
        enabled=True, route_timeout_seconds=ROUTE_TIMEOUT_SECONDS_MAX
    )
    assert harness.route_timeout_seconds == ROUTE_TIMEOUT_SECONDS_MAX


def test_route_timeout_of_seven_is_rejected():
    with pytest.raises(ValueError, match="1..6"):
        RouterHarness(enabled=True, route_timeout_seconds=7)


def test_route_timeout_below_the_minimum_is_rejected():
    with pytest.raises(ValueError, match="1..6"):
        RouterHarness(enabled=True, route_timeout_seconds=0)


def test_router_deadline_is_not_tighter_than_the_harness_cap():
    # C2 (2026-12-08): the deadline IS the harness cap (6s) — the 7s
    # frame minus 1s margin — never the 7s frame itself (margin 0).
    assert understand._ROUTER_DEADLINE_SECONDS == ROUTE_TIMEOUT_SECONDS_MAX
    assert router_nodes._ROUTER_DEADLINE_SECONDS == ROUTE_TIMEOUT_SECONDS_MAX
    assert understand._ROUTER_DEADLINE_SECONDS == 6
    assert understand._ROUTER_DEADLINE_SECONDS < FRAME_TIMEOUT_SECONDS
    # A 5s mission timeout must not be clipped by the node deadline.
    assert understand._ROUTER_DEADLINE_SECONDS >= 5
