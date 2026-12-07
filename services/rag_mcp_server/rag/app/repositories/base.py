from __future__ import annotations

from typing import TypeVar

from sqlalchemy.orm import Session

T = TypeVar("T")


class BaseRepository:
    def __init__(self, db: Session):
        self.db = db

    def get(self, model: type[T], pk) -> T | None:
        return self.db.get(model, pk)

    def add(self, obj: T) -> T:
        self.db.add(obj)
        return obj