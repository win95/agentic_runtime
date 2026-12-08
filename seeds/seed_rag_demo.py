"""Seed demo RAG data through the rag service (HTTP only).

Usage:
    python -m seeds.seed_rag_demo [--dry-run] [--wait]
    # or via compose (seed-rag service, profile `seed-rag`):
    docker compose --profile seed-rag run --rm seed-rag

What it seeds (same demo corpus as the old platform seed, O21/O22/
O23/O24 + archived O20, October 2026):

  1. Ontology via the rag service REST API (synchronous, verified):
     metadata (classes / object properties / data properties) ->
     entities -> relationships -> projection drain to Neo4j.
  2. The 7 technical documents as ``documents.json`` in the rag
     ingest inbox (``RAG_INGEST_INBOX_DIR``). The file is picked up by
     the rag-beat batch ingest into the ``technical_documents``
     collection — there is NO REST endpoint that ingests a document
     straight into that collection (see "Known gaps" in
     services/rag_mcp_server/README.md). ``--wait`` polls Qdrant
     until the documents appear.

This module NEVER touches a database or Qdrant/Neo4j directly: the
platform DB no longer has the documents/ingest/ontology tables
(migration 0018_drop_rag_tables) and the Qdrant/ontology client code
moved under services/rag_mcp_server/ with PR #21. Env:

    RAG_SERVICE_URL       rag service base URL (default
                          http://localhost:8002; in compose the
                          seed-rag service sets http://rag-mcp-server:8002)
    RAG_SERVICE_API_KEY   X-API-Key for the rag service (same value as
                          the rag-mcp-server service reads; required —
                          the ontology/documents routers are API-key
                          protected)
    QDRANT_URL            only used by --wait (default
                          http://localhost:6333)
    QDRANT_COLLECTION     collection the documents land in (default
                          technical_documents)
    RAG_INGEST_INBOX_DIR  inbox dir for documents.json (default
                          services/rag_mcp_server/rag/ingest/inbox,
                          relative to the repo root)

Run AFTER the platform seed (`make seed` / profile `setup`): the
DOCUMENTED_BY relations point at the demo documents, and the fault
rows they document live in the platform DB.

Idempotency: re-running changes nothing. Metadata creates skip ids
that already exist; entity/relationship writes are idempotent in the
rag write service (same properties -> state hash matches -> noop);
the inbox file is only rewritten when its content changes, and the
beat's watermark skips an already-ingested file. (If the demo corpus
itself changes, the beat needs a forced re-ingest — see the README.)

--dry-run validates the RAG seed rows' own invariants and prints the
planned counts without any HTTP call or file write.

KNOWN FIDELITY GAP: the rag REST API has no `status` field on
POST /ontology/entities, so O20 seeds as `active` here although the
old platform seed marked it `archived`. The `status: retired`
property on motor-M0 is a plain property and IS preserved. Until the
rag service accepts a status on entity create, O20's archived state
is lost in the demo seed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx

from seeds.demo_data import DOCUMENTS, RELATIONS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Demo ontology data — FROZEN COPY of the tables in seeds/seed_ontology_demo.py.
# That module cannot be imported anymore: its top-level imports
# (app.core.db, ontology.canonical.*, ontology.projection.*) refer to
# platform code PR #21 moved under services/rag_mcp_server/ (and to
# platform tables migration 0018 dropped). Until seed_ontology_demo.py
# is deleted, keep the two copies in sync by hand; the --dry-run counts
# below catch a drift in row counts, not in property values.
# ---------------------------------------------------------------------------

METADATA_CLASSES = [
    ("Asset", "Asset", "Physical asset, e.g. a passenger elevator"),
    ("Building", "Building", "A building containing assets"),
    ("Component", "Component", "A component of an asset"),
    ("Document", "Document", "A technical document"),
]

METADATA_OBJECT_PROPERTIES = [
    # (id, domain, range, inverse_of)
    ("PART_OF", "Asset", "Building", "HAS_COMPONENT"),
    ("HAS_COMPONENT", "Asset", "Component", "PART_OF"),
    ("LOCATED_IN", "Asset", "Building", None),
    ("RELATED_TO", "any", "any", None),
    ("DOCUMENTED_BY", "Asset", "Document", None),
]

METADATA_DATA_PROPERTIES = [
    # (id, domain, datatype, required)
    ("name", "Asset", "str", False),
    ("building_id", "Asset", "str", False),
    ("asset_class", "Asset", "str", False),
    ("name", "Building", "str", False),
    ("address", "Building", "str", False),
    ("floors", "Building", "int", False),
    ("asset_class", "Building", "str", False),
    ("name", "Component", "str", False),
    ("component_class", "Component", "str", False),
    ("manufacturer", "Component", "str", False),
    ("installed", "Component", "str", False),
    ("location", "Component", "str", False),
    ("firmware", "Component", "str", False),
    ("last_pad_change", "Component", "str", False),
    ("title", "Document", "str", False),
    ("category", "Document", "str", False),
]

# (entity_type, entity_key) -> properties, in the old seed's write order
# (O21, then relation endpoints, then the extra entities).
ENTITY_PROPERTIES: dict[tuple[str, str], dict] = {
    ("Asset", "O21"): {
        "name": "Passenger elevator O21",
        "building_id": "building-B1",
        "asset_class": "elevator",
    },
    ("Building", "building-B1"): {
        "name": "Building B1 — Daeha Business Center",
        "address": "360 Kim Ma, Ba Dinh, Hanoi",
        "floors": 20,
        "asset_class": "building",
    },
    ("Component", "motor-M2"): {
        "name": "Traction motor M2",
        "component_class": "traction_motor",
        "manufacturer": "Otis",
        "installed": "2019-03-15",
    },
    ("Component", "door-sensor-DS1"): {
        "name": "Door sensor DS1",
        "component_class": "door_sensor",
        "location": "car door",
    },
    ("Component", "controller-C1"): {
        "name": "Controller C1",
        "component_class": "controller",
        "firmware": "v2.4.1",
    },
    ("Component", "brake-BK1"): {
        "name": "Brake BK1",
        "component_class": "brake",
        "last_pad_change": "2026-10-14",
    },
    ("Building", "building-B2"): {
        "name": "Building B2 — The Nine",
        "address": "Cau Giay, Hanoi",
        "floors": 18,
        "asset_class": "building",
    },
    ("Asset", "O22"): {
        "name": "Passenger elevator O22",
        "building_id": "building-B2",
        "asset_class": "elevator",
    },
    ("Component", "motor-M3"): {
        "name": "Traction motor M3",
        "component_class": "traction_motor",
        "manufacturer": "Otis",
        "installed": "2020-06-01",
    },
    ("Component", "controller-C2"): {
        "name": "Controller C2",
        "component_class": "controller",
        "firmware": "v2.4.1",
    },
    ("Asset", "O23"): {
        "name": "Passenger elevator O23",
        "building_id": "building-B2",
        "asset_class": "elevator",
    },
    ("Asset", "O24"): {
        "name": "Passenger elevator O24",
        "building_id": "building-B2",
        "asset_class": "elevator",
    },
    # O20 was `archived` in the old seed; the REST API has no status
    # field, so it seeds as active (see module docstring).
    ("Asset", "O20"): {
        "name": "Freight elevator O20 (retired)",
        "building_id": "building-B1",
        "asset_class": "elevator",
    },
    ("Component", "motor-M0"): {
        "name": "Traction motor M0",
        "component_class": "traction_motor",
        "status": "retired",
    },
    ("Document", "doc-door-sensor"): {
        "title": "Door sensor troubleshooting — passenger elevators",
        "category": "door_system",
    },
    ("Document", "doc-motor-overheat"): {
        "title": "Traction motor overheating — causes and remedies",
        "category": "traction",
    },
    ("Document", "doc-brake-inspection"): {
        "title": "Brake system inspection — lining wear limits",
        "category": "brake_system",
    },
}

# Inbox file name: the stem before the first "-" decides the row type
# (rag ingest schemas); "documents" -> DocumentRow.
INBOX_FILENAME = "documents.json"
INBOX_DOC_KEYS = (
    "id", "title", "content", "category",
    "node_ids", "asset_id", "component_id", "building_id",
)

DEFAULT_RAG_URL = "http://localhost:8002"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "technical_documents"
DEFAULT_INBOX_DIR = "services/rag_mcp_server/rag/ingest/inbox"


class RagError(Exception):
    """A rag service call failed (unreachable or non-2xx)."""


def _validate_rag_rows() -> dict:
    """Validate the RAG seed rows (no store touched, no RAG import).

    Same invariants seeds.demo_data.validate() used to enforce for
    the RAG half: unique document ids, non-empty title/content,
    >=80% node-link coverage, well-formed relations whose
    DOCUMENTED_BY targets are seeded documents.
    """
    import os

    doc_ids = [doc["id"] for doc in DOCUMENTS]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("duplicate ids in documents")
    for doc in DOCUMENTS:
        if not (doc["title"].strip() and doc["content"].strip()):
            raise ValueError(f"document {doc['id']} has empty title or content")
    linked = sum(1 for doc in DOCUMENTS if doc.get("node_ids"))
    coverage = linked / len(DOCUMENTS) if DOCUMENTS else 0.0
    if coverage < 0.8:
        raise ValueError(f"document linking coverage {coverage:.2f} below 0.80")
    known_assets = {"O20", "O21", "O22", "O23", "O24"}
    for rel in RELATIONS:
        if len(rel) != 5:
            raise ValueError(f"malformed relation: {rel}")
        from_id, _from_label, rel_type, to_id, to_label = rel
        if from_id not in known_assets:
            raise ValueError(f"relation does not start at a known asset: {rel}")
        if not (rel_type.isupper() and rel_type.replace("_", "").isalpha()):
            raise ValueError(f"relation {rel_type!r} must be UPPER_SNAKE_CASE")
        if rel_type == "DOCUMENTED_BY" and (
            to_label != "Document" or to_id not in set(doc_ids)
        ):
            raise ValueError(f"DOCUMENTED_BY target is not a seeded document: {rel}")
    return {
        "documents": len(DOCUMENTS),
        "relations": len(RELATIONS),
        "entities": len(ENTITY_PROPERTIES),
        "classes": len(METADATA_CLASSES),
        "object_properties": len(METADATA_OBJECT_PROPERTIES),
        "data_properties": len(METADATA_DATA_PROPERTIES),
        "linking_coverage": coverage,
        "inbox_dir_default": os.environ.get(
            "RAG_INGEST_INBOX_DIR", DEFAULT_INBOX_DIR
        ),
    }


def build_inbox_documents() -> list[dict]:
    """The 7 demo documents as ingest DocumentRow dicts (stable ids)."""
    return [
        {key: doc.get(key) for key in INBOX_DOC_KEYS} for doc in DOCUMENTS
    ]


def ordered_entities() -> list[tuple[str, str, dict]]:
    """Entities in seed order: known properties first, then any bare
    relation endpoint the tables do not cover (properties={})."""
    seen: list[tuple[str, str, dict]] = [
        (entity_type, key, props)
        for (entity_type, key), props in ENTITY_PROPERTIES.items()
    ]
    known = {(t, k) for t, k, _ in seen}
    for from_id, from_label, _rel, to_id, to_label in RELATIONS:
        for entity_type, key in ((from_label, from_id), (to_label, to_id)):
            if (entity_type, key) not in known:
                seen.append((entity_type, key, {}))
                known.add((entity_type, key))
    return seen


class RagClient:
    """Minimal HTTP client for the rag service REST API."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": api_key} if api_key else {}
        # trust_env=False: the rag service is an internal address
        # (localhost / rag-mcp-server) that must never go through a
        # proxy. The VM's default no_proxy carries bracketed IPv6
        # entries that make httpx fail parsing localhost URLs
        # (InvalidURL "Invalid port: ':1]'") — same quirk as the BE
        # OIDC client, which also uses trust_env=False.
        self._client = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=30.0,
            trust_env=False,
        )

    def close(self) -> None:
        self._client.close()

    def wait_healthy(self, timeout_seconds: float = 60.0) -> None:
        """Poll GET /health until the service answers (it has no
        compose healthcheck; depends_on only waits for container
        start). Raises RagError on timeout."""
        deadline = time.monotonic() + timeout_seconds
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            try:
                resp = self._client.get("/health")
                if resp.status_code == 200:
                    return
                last_exc = RagError(f"GET /health -> HTTP {resp.status_code}")
            except (httpx.HTTPError, RagError) as exc:  # noqa: BLE001
                last_exc = exc
            time.sleep(2.0)
        raise RagError(
            f"rag service at {self.base_url} did not become healthy "
            f"within {timeout_seconds:.0f}s: {last_exc}"
        )

    def _get(self, path: str) -> dict | list:
        try:
            resp = self._client.get(path)
        except httpx.HTTPError as exc:
            raise RagError(f"GET {path} failed: {exc}") from exc
        if resp.status_code != 200:
            raise RagError(
                f"GET {path} -> HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json()

    def _post(self, path: str, payload: dict, timeout: float = 30.0) -> dict:
        try:
            resp = self._client.post(path, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            raise RagError(f"POST {path} failed: {exc}") from exc
        if resp.status_code not in (200, 201):
            raise RagError(
                f"POST {path} -> HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json()

    def seed_metadata(self) -> dict:
        """Create metadata rows, skipping ids that already exist."""
        counts = {"classes": 0, "object_properties": 0, "data_properties": 0}
        existing_classes = {
            row["id"] for row in self._get("/ontology/classes")
        }
        for class_id, name, description in METADATA_CLASSES:
            if class_id in existing_classes:
                continue
            self._post(
                "/ontology/classes",
                {"id": class_id, "name": name, "description": description},
            )
            counts["classes"] += 1
        existing_obj = {
            row["id"] for row in self._get("/ontology/object-properties")
        }
        for prop_id, domain, range_, inverse_of in METADATA_OBJECT_PROPERTIES:
            if prop_id in existing_obj:
                continue
            self._post(
                "/ontology/object-properties",
                {
                    "id": prop_id,
                    "domain": domain,
                    "range": range_,
                    "inverse_of": inverse_of,
                },
            )
            counts["object_properties"] += 1
        existing_data = {
            row["id"] for row in self._get("/ontology/data-properties")
        }
        for prop_id, domain, datatype, required in METADATA_DATA_PROPERTIES:
            if prop_id in existing_data:
                continue
            self._post(
                "/ontology/data-properties",
                {
                    "id": prop_id,
                    "domain": domain,
                    "datatype": datatype,
                    "required": required,
                },
            )
            counts["data_properties"] += 1
        return counts

    def seed_entities(self) -> dict:
        """POST every entity; the write service no-ops on identical
        state, so re-running is safe. Returns applied/replayed counts."""
        applied = replayed = 0
        for entity_type, key, props in ordered_entities():
            result = self._post(
                "/ontology/entities",
                {
                    "entity_type": entity_type,
                    "entity_key": key,
                    "properties": props,
                },
            )
            if result.get("applied"):
                applied += 1
            else:
                replayed += 1
        return {"applied": applied, "replayed": replayed}

    def seed_relationships(self) -> dict:
        """POST every relation (same idempotency as entities)."""
        applied = replayed = 0
        for from_id, from_label, rel_type, to_id, to_label in RELATIONS:
            result = self._post(
                "/ontology/relationships",
                {
                    "relationship_type": rel_type,
                    "source_type": from_label,
                    "source_key": from_id,
                    "target_type": to_label,
                    "target_key": to_id,
                    "properties": None,
                },
            )
            if result.get("applied"):
                applied += 1
            else:
                replayed += 1
        return {"applied": applied, "replayed": replayed}

    def project_drain(self, max_passes: int = 10) -> dict:
        """Drain L1 -> Neo4j until the queue is empty. Fails when rows
        go dead or error; a zero-processed pass with rows still pending
        means the projection store is down."""
        total_processed = total_errors = 0
        for _ in range(max_passes):
            result = self._post(
                "/ontology/internal/project-drain", {}, timeout=120.0
            )
            total_processed += result.get("processed", 0)
            total_errors += result.get("errors", 0)
            if result.get("dead", 0) or result.get("dead_total", 0):
                raise RagError(
                    f"projection drain went dead: {result}"
                )
            if result.get("pending", 0) == 0:
                break
            if result.get("processed", 0) == 0:
                raise RagError(
                    "projection drain stalled with rows pending "
                    f"(Neo4j/store down?): {result}"
                )
        else:
            raise RagError(
                f"projection drain did not empty the queue in {max_passes} passes"
            )
        if total_errors:
            raise RagError(
                f"projection drain had {total_errors} errors "
                f"(processed={total_processed})"
            )
        return {"processed": total_processed}


def write_inbox_file(inbox_dir: str | Path) -> tuple[Path, int, bool]:
    """Write documents.json for the rag-beat batch ingest.

    Returns (path, doc count, changed). The file is only rewritten
    when its content changes, so the beat's watermark keeps skipping
    it on re-runs.
    """
    inbox_path = Path(inbox_dir)
    inbox_path.mkdir(parents=True, exist_ok=True)
    target = inbox_path / INBOX_FILENAME
    content = json.dumps(build_inbox_documents(), indent=2, ensure_ascii=False)
    content += "\n"
    if target.exists() and target.read_text(encoding="utf-8") == content:
        return target, len(DOCUMENTS), False
    target.write_text(content, encoding="utf-8")
    return target, len(DOCUMENTS), True


def wait_for_documents(
    qdrant_url: str,
    collection: str,
    expected: int,
    timeout_seconds: float,
    poll_seconds: float = 15.0,
) -> bool:
    """Poll Qdrant until the collection holds >= expected points."""
    deadline = time.monotonic() + timeout_seconds
    url = f"{qdrant_url.rstrip('/')}/collections/{collection}"
    # trust_env=False: same proxy-env quirk as RagClient (localhost /
    # internal Qdrant must never go through a proxy).
    with httpx.Client(timeout=10.0, trust_env=False) as client:
        while True:
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    points = resp.json()["result"]["points_count"]
                    logger.info("Qdrant %s: %s points", collection, points)
                    if points >= expected:
                        return True
            except (httpx.HTTPError, KeyError, TypeError) as exc:  # noqa: BLE001
                logger.info("Qdrant poll failed (retrying): %s", exc)
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_seconds)


def main(argv: list[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(
        description="Seed demo RAG data via the rag service (ontology REST + inbox JSON)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate the RAG seed rows and print counts without any HTTP call or file write",
    )
    parser.add_argument(
        "--wait", action="store_true",
        help="after writing the inbox file, poll Qdrant until the documents are ingested",
    )
    parser.add_argument(
        "--wait-seconds", type=float, default=1900.0,
        help="max seconds --wait polls (default 1900: covers one rag-beat interval of 1800s)",
    )
    parser.add_argument(
        "--rag-url", default=None,
        help="rag service base URL (default: $RAG_SERVICE_URL or http://localhost:8002)",
    )
    parser.add_argument(
        "--inbox-dir", default=None,
        help="inbox dir for documents.json (default: $RAG_INGEST_INBOX_DIR or "
        "services/rag_mcp_server/rag/ingest/inbox under the repo root)",
    )
    parser.add_argument(
        "--skip-ontology", action="store_true",
        help="skip the ontology REST seed (documents only)",
    )
    parser.add_argument(
        "--skip-documents", action="store_true",
        help="skip writing the inbox documents file (ontology only)",
    )
    args = parser.parse_args(argv)

    try:
        counts = _validate_rag_rows()
    except ValueError as exc:
        print(f"Seed data invalid: {exc}")
        return 1

    rag_url = args.rag_url or os.environ.get("RAG_SERVICE_URL", DEFAULT_RAG_URL)
    qdrant_url = os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)
    collection = os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION)
    inbox_dir = args.inbox_dir or os.environ.get(
        "RAG_INGEST_INBOX_DIR", DEFAULT_INBOX_DIR
    )
    inbox_path = Path(inbox_dir)
    if not inbox_path.is_absolute():
        repo_root = Path(__file__).resolve().parents[1]
        inbox_path = repo_root / inbox_path

    if args.dry_run:
        print(
            f"Dry run OK: {counts['documents']} documents + "
            f"{counts['relations']} relations + {counts['entities']} "
            f"entities + {counts['classes']} classes + "
            f"{counts['object_properties']} object properties + "
            f"{counts['data_properties']} data properties "
            f"(linking coverage {counts['linking_coverage']:.0%}). "
            f"No HTTP call, no file write. Inbox file would be "
            f"{inbox_path / INBOX_FILENAME}."
        )
        return 0

    api_key = os.environ.get("RAG_SERVICE_API_KEY", "")
    if not api_key:
        print(
            "WARNING: RAG_SERVICE_API_KEY is empty — the rag service "
            "will reject the ontology calls unless it runs with an "
            "empty key too. Set it in .env (same value as rag-mcp-server)."
        )

    if not args.skip_ontology:
        print(
            "NOTE: O20 seeds as active — the rag REST API has no "
            "status field on POST /ontology/entities (old seed had it "
            "archived). See the module docstring."
        )
        client = RagClient(rag_url, api_key)
        try:
            client.wait_healthy()
            meta = client.seed_metadata()
            print(
                f"Ontology metadata: +{meta['classes']} classes, "
                f"+{meta['object_properties']} object properties, "
                f"+{meta['data_properties']} data properties "
                "(0 = already present)"
            )
            entities = client.seed_entities()
            print(
                f"Ontology entities: {entities['applied']} applied, "
                f"{entities['replayed']} replayed (already present)"
            )
            relations = client.seed_relationships()
            print(
                f"Ontology relations: {relations['applied']} applied, "
                f"{relations['replayed']} replayed (already present)"
            )
            drain = client.project_drain()
            print(
                f"Projection drain: {drain['processed']} rows projected "
                "to Neo4j (queue empty)"
            )
        except RagError as exc:
            print(f"FAIL: rag service seed failed: {exc}")
            return 1
        finally:
            client.close()
    else:
        print("Ontology seed skipped (--skip-ontology).")

    if not args.skip_documents:
        try:
            target, n_docs, changed = write_inbox_file(inbox_path)
        except OSError as exc:
            print(f"FAIL: could not write inbox file in {inbox_path}: {exc}")
            return 1
        print(
            f"Inbox: {n_docs} documents -> {target} "
            f"({'written' if changed else 'unchanged, beat will skip it'}). "
            "The rag-beat batch ingest picks it up within one "
            "ingest interval (default 1800s) into collection "
            f"{collection!r}."
        )
        if args.wait:
            print(
                f"Waiting up to {args.wait_seconds:.0f}s for Qdrant "
                f"collection {collection!r} to hold >= {n_docs} points ..."
            )
            if not wait_for_documents(
                qdrant_url, collection, n_docs, args.wait_seconds
            ):
                print(
                    "FAIL: documents did not appear in Qdrant in time. "
                    "Check the rag-beat/rag-worker logs and the ingest "
                    "watermark (rag_service.ingest_runs); re-run with "
                    "--wait once the beat has fired."
                )
                return 1
            print(f"Qdrant: collection {collection!r} holds the documents.")
    else:
        print("Documents inbox skipped (--skip-documents).")

    print("RAG seed complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
