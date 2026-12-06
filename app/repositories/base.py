"""Base repository — shared session helpers.

Repositories never commit: the calling service owns the unit of work
and commits at exactly the points it did before this layer existed.
"""

from __future__ import annotations

from typing import TypeVar

from sqlalchemy.orm import Session

T = TypeVar("T")


class BaseRepository:
    """Thin wrapper over one sync ``Session``."""

    def __init__(self, db: Session):
        self.db = db

    def get(self, model: type[T], pk) -> T | None:
        return self.db.get(model, pk)

    def add(self, obj: T) -> T:
        self.db.add(obj)
        return obj

    def delete(self, obj: T) -> None:
        self.db.delete(obj)

    def merge(self, obj: T) -> T:
        return self.db.merge(obj)
