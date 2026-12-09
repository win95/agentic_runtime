"""Synthetic guest-channel tools registered for layer enforcement."""

from __future__ import annotations

import logging

from runtime.guest_output import guest_reply_tool
from runtime.harness.registry import guest_output_capabilities
from runtime.tools.registry import registry

logger = logging.getLogger(__name__)

GUEST_REPLY_TOOL = guest_reply_tool()


def register_guest_channel_tools_from_seeds() -> None:
    """Gọi từ: runtime/tools/guest_channel_tools.py::<module>"""
    for capability in guest_output_capabilities():
        registry.register(
            GUEST_REPLY_TOOL,
            capability=capability,
            read_only=True,
        )


register_guest_channel_tools_from_seeds()