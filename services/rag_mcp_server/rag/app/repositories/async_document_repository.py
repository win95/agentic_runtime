"""Async document repositories — ``Document`` and ``DocumentACL`` rows.

Async mirror of ``app.repositories.document_repository``: same methods
and semantics, ``select()`` API only. No commit here — services own it.
"""

from __future__ import annotations

from sqlalchemy import select

from services.rag_mcp_server.rag.app.models.document import Document, DocumentACL
from services.rag_mcp_server.rag.app.repositories.async_base import AsyncBaseRepository

READ = "read"
WRITE = "write"


class AsyncDocumentRepository(AsyncBaseRepository):
    """Data access for document version rows. No commit here."""

    async def latest_row(self, doc_id: str) -> Document | None:
        result = await self.db.execute(
            select(Document)
            .where(Document.doc_id == doc_id)
            .order_by(Document.version.desc())
            .limit(1)
        )
        return result.scalars().first()

    async def get_version(self, doc_id: str, version: int) -> Document | None:
        result = await self.db.execute(
            select(Document)
            .where(Document.doc_id == doc_id)
            .where(Document.version == version)
            .limit(1)
        )
        return result.scalars().first()

    async def list_all(self) -> list[Document]:
        """Every version row, ordered by doc id (service picks latest)."""
        result = await self.db.execute(
            select(Document).order_by(Document.doc_id)
        )
        return list(result.scalars().all())

    async def find_latest_by_filename_service_owned(
        self, filename: str
    ) -> Document | None:
        """Latest service-owned document row with this filename, or None."""
        result = await self.db.execute(
            select(Document)
            .where(Document.filename == filename)
            .where(Document.owner_user_id.is_(None))
            .order_by(Document.version.desc())
        )
        rows = result.scalars().all()
        return rows[0] if rows else None

    def add(self, row: Document) -> Document:  # type: ignore[override]
        self.db.add(row)
        return row


class AsyncDocumentACLRepository(AsyncBaseRepository):
    """Data access for document ACL grants. No commit here."""

    async def has_grant(
        self, doc_id: str, principal: str, permission: str
    ) -> bool:
        """True when ``principal`` holds ``permission`` on ``doc_id``.

        A ``write`` grant implies ``read``.
        """
        stmt = (
            select(DocumentACL)
            .where(DocumentACL.doc_id == doc_id)
            .where(DocumentACL.principal_user_id == principal)
        )
        if permission == READ:
            stmt = stmt.where(DocumentACL.permission.in_([READ, WRITE]))
        else:
            stmt = stmt.where(DocumentACL.permission == WRITE)
        result = await self.db.execute(stmt.limit(1))
        return result.scalars().first() is not None

    async def merge_grant(self, acl: DocumentACL) -> DocumentACL:
        """Insert-or-update one grant (additive only, no revocation)."""
        return await self.db.merge(acl)
