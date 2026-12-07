"""Inbox sources for batch ingest (Option B).

Two sources, one interface — ``list_files()`` returns
``[(name, content_bytes)]`` sorted by name:

- :class:`LocalDirSource`: ``*.json`` files in a directory. This is the
  default and what ``make ingest`` uses.
- :class:`MinioInboxSource`: objects in the ``ingest-inbox`` bucket.
  Files stay in the bucket after a run; the watermark (one
  ``IngestRun`` per file, see ``ingest/run.py``) is what stops a
  re-run from reprocessing them, so clean the bucket up on your own
  retention schedule.
- :class:`DocumentStoreSource`: the managed document store
  (``app.services.document_service``) as an inbox — one
  ``documents-*.json`` file per document version, chunked into
  ``DocumentRow`` rows. This is the upload→RAG bridge (B3, D6): a
  file uploaded to the document store (by hand, or by the Lark Base /
  Docs ingest in ``app.services.lark_ingest_service``) reaches the
  worker's Qdrant collection through the normal batch path, with no
  second copy of the file anywhere.
"""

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
    """Split text into <= ``chunk_chars`` chunks on paragraph boundaries.

    Paragraphs longer than one chunk are hard-split. Empty text
    yields no chunks; a short text yields exactly one chunk.
    """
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
    """Read the managed document store as ingest files (upload→RAG bridge).

    One ``documents-<prefix>-<doc_id>-v<version>.json`` file per
    document's latest version, each row one chunk
    (``id`` = ``<doc_id>#v<version>#c<n>``) with provenance
    (``source_doc_id`` / ``source_version`` / ``source`` /
    ``source_ref``) so retrieval can link a hit back to its original
    and a re-ingest of a new version can drop the old version's
    chunks. The file name carries the version, so the watermark skips
    unchanged documents and reprocesses a new version exactly once.

    Only service-owned documents are read (``user=None`` — the
    service-key view): a user's private upload never enters the
    shared worker collection. Non-text content (bytes that do not
    decode as UTF-8) is skipped with a warning — v1 ingests text
    only. Listing downloads every latest version's bytes on each
    run; the watermark still skips the embed/upsert work for
    unchanged files.
    """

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
