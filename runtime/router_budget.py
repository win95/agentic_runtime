"""Shared Lark-frame HTTP budget and the derived router timeout cap.

The frame's outbound platform calls (``POST /router/route``,
``POST /executions``, …) must finish within ``FRAME_TIMEOUT_SECONDS``
(D-LARK-19). ``ROUTE_TIMEOUT_SECONDS_MAX`` leaves one second so the
frame can still finish the HTTP call after the model returns. A
mission that sets the router to 5s therefore has ~2s of margin inside
the 7s frame budget.
"""

from __future__ import annotations

FRAME_TIMEOUT_SECONDS = 7.0
ROUTE_TIMEOUT_SECONDS_MIN = 1
ROUTE_TIMEOUT_SECONDS_MAX = int(FRAME_TIMEOUT_SECONDS) - 1  # 6
