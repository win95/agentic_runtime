"""Shared Lark-frame HTTP budget and the derived router timeout cap."""

from __future__ import annotations

FRAME_TIMEOUT_SECONDS = 7.0
ROUTE_TIMEOUT_SECONDS_MIN = 1
ROUTE_TIMEOUT_SECONDS_MAX = int(FRAME_TIMEOUT_SECONDS) - 1  # 6
