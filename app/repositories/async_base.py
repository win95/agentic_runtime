"""Async base repository — shared session helpers.

Async mirror of ``app.repositories.base.BaseRepository``: same rule —
repositories never commit; the calling service owns the unit of work
and commits at exactly the points it did on the sync path. ``add`` is
still a plain (non-awaitable) call on ``AsyncSession``; ``get`` /
``delete`` / ``merge`` / ``execute`` are coroutines and must be awaited.
"""

from __future__ import annotations

from typing import TypeVar

from sqlalchemy.ext.asyncio import AsyncSession

T = TypeVar("T")


class AsyncBaseRepository:
    """Thin wrapper over one async ``AsyncSession``."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get(self, model: type[T], pk) -> T | None:
        return await self.db.get(model, pk)

    def add(self, obj: T) -> T:
        self.db.add(obj)
        return obj

    async def delete(self, obj: T) -> None:
        await self.db.delete(obj)

    async def merge(self, obj: T) -> T:
        return await self.db.merge(obj)
