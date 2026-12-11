"""Inbox sources for batch ingest (Option B)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Worker-RAG chunk size: under the DocumentRow 10,000-char cap, with
# headroom for the title + provenance payload. Chunks split on
# paragraph boundaries where possible.
WORKER_CHUNK_CHARS = 8000


def chunk_text(text: str, *, chunk_chars: int = WORKER_CHUNK_CHARS) -> list[str]:
    """Split text into <= ``chunk_chars`` chunks on paragraph boundaries."""
    paragraphs = [p for p in (text or "").split("\n\n")]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip("\n")
        if not paragraph:
            continue
        if len(paragraph) > chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(paragraph), chunk_chars):
                chunks.append(paragraph[start:start + chunk_chars])
            continue
        joined = f"{current}\n\n{paragraph}" if current else paragraph
        if len(joined) <= chunk_chars:
            current = joined
        else:
            chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


class DocumentStoreSource:
    """Read the managed document store as ingest files (upload→RAG bridge)."""

    def __init__(self, db, *, user: dict | None = None,
                 filename_prefix: str = "documents-lark-worker") -> None:
        self.db = db
        self.user = user
        self.filename_prefix = filename_prefix

    def list_files(self) -> list[tuple[str, bytes]]:
        from services.rag_mcp_server.rag.app.services import document_service

        out = []
        for row in document_service.list_documents(self.db, self.user):
            _row, content = document_service.download(
                self.db, row.doc_id, self.user, version=row.version
            )
            if content is None:
                logger.warning(
                    "DocumentStoreSource: could not download %s; skipping",
                    row.doc_id,
                )
                continue
            try:
                text = bytes(content).decode("utf-8")
            except UnicodeDecodeError:
                logger.warning(
                    "DocumentStoreSource: %s is not UTF-8 text; skipping",
                    row.doc_id,
                )
                continue
            if not text.strip():
                continue
            chunks = chunk_text(text)
            rows = [
                {
                    "id": f"{row.doc_id}#v{row.version}#c{n}",
                    "title": row.title or row.filename,
                    "content": chunk,
                    "source_doc_id": row.doc_id,
                    "source_version": row.version,
                    "source": "document-store",
                    "source_ref": f"document:{row.doc_id}",
                    "chunk_index": n,
                    "chunk_count": len(chunks),
                }
                for n, chunk in enumerate(chunks)
            ]
            name = (
                f"{self.filename_prefix}-{row.doc_id}-v{row.version}.json"
            )
            out.append((name, json.dumps(rows, ensure_ascii=False).encode("utf-8")))
        out.sort(key=lambda item: item[0])
        return out


class LocalDirSource:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def list_files(self) -> list[tuple[str, bytes]]:
        if not self.directory.is_dir():
            logger.warning("Ingest inbox %s does not exist — nothing to do", self.directory)
            return []
        out = []
        for path in sorted(self.directory.glob("*.json")):
            out.append((path.name, path.read_bytes()))
        return out


class MinioInboxSource:
    def __init__(self, bucket: str) -> None:
        self.bucket = bucket

    def list_files(self) -> list[tuple[str, bytes]]:
        from infra.minio_client import get_client

        client = get_client()
        out = []
        try:
            objects = client.list_objects(self.bucket, recursive=True)
        except Exception as exc:  # noqa: BLE001 — no bucket, no files
            logger.warning("Could not list ingest bucket %s: %s", self.bucket, exc)
            return []
        for obj in sorted(objects, key=lambda o: o.object_name):
            if not obj.object_name.endswith(".json"):
                continue
            response = client.get_object(self.bucket, obj.object_name)
            try:
                out.append((obj.object_name, response.read()))
            finally:
                response.close()
                response.release_conn()
        return out
