"""Per-agent grounding config — which tool results ground a guest reply."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GroundingConfig:
    """Tool names + price field names that ground a guest reply."""

    quote_tools: frozenset[str] = frozenset()
    availability_tool: str = ""
    rates_tool: str = ""
    total_price_field: str = ""
    per_night_field: str = ""
    currency_field: str = ""
    room_field: str = ""
    rates_key: str = ""
    booking_id_field: str = ""
    policy_search_tool: str = ""
    policy_read_tool: str = ""

    @property
    def policy_tools(self) -> frozenset[str]:
        return frozenset(
            t for t in (self.policy_search_tool, self.policy_read_tool) if t
        )
