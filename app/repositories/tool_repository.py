"""Tool repository — ``Tool`` metadata rows."""

from __future__ import annotations

from app.repositories.base import BaseRepository
from infra.models.catalog import Tool


class ToolRepository(BaseRepository):
    """Data access for tool metadata rows. Read-only — no commit here."""

    def list(self) -> list[Tool]:
        return self.db.query(Tool).order_by(Tool.name).all()
