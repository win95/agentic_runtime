"""Document repositories — ``Document`` and ``DocumentACL`` rows."""

from __future__ import annotations

from services.rag_mcp_server.rag.app.models.document import Document, DocumentACL
from services.rag_mcp_server.rag.app.repositories.base import BaseRepository

READ = "read"
WRITE = "write"


class DocumentRepository(BaseRepository):
    """Data access for document version rows. No commit here."""

    def latest_row(self, doc_id: str) -> Document | None:
        return (
            self.db.query(Document)
            .filter(Document.doc_id == doc_id)
            .order_by(Document.version.desc())
            .first()
        )

    def get_version(self, doc_id: str, version: int) -> Document | None:
        return (
            self.db.query(Document)
            .filter(Document.doc_id == doc_id)
            .filter(Document.version == version)
            .first()
        )

    def list_all(self) -> list[Document]:
        """Every version row, ordered by doc id (service picks latest)."""
        return self.db.query(Document).order_by(Document.doc_id).all()

    def find_latest_by_filename_service_owned(
        self, filename: str
    ) -> Document | None:
        """Latest service-owned document row with this filename, or None."""
        rows = (
            self.db.query(Document)
            .filter(Document.filename == filename)
            .filter(Document.owner_user_id.is_(None))
            .order_by(Document.version.desc())
            .all()
        )
        return rows[0] if rows else None

    def add(self, row: Document) -> Document:  # type: ignore[override]
        self.db.add(row)
        return row


class DocumentACLRepository(BaseRepository):
    """Data access for document ACL grants. No commit here."""

    def has_grant(
        self, doc_id: str, principal: str, permission: str
    ) -> bool:
        """True when ``principal`` holds ``permission`` on ``doc_id``.

        A ``write`` grant implies ``read``.
        """
        query = (
            self.db.query(DocumentACL)
            .filter(DocumentACL.doc_id == doc_id)
            .filter(DocumentACL.principal_user_id == principal)
        )
        if permission == READ:
            query = query.filter(
                DocumentACL.permission.in_([READ, WRITE])
            )
        else:
            query = query.filter(DocumentACL.permission == WRITE)
        return query.first() is not None

    def merge_grant(self, acl: DocumentACL) -> DocumentACL:
        """Insert-or-update one grant (additive only, no revocation)."""
        return self.db.merge(acl)
