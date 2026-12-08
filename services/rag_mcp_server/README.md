# rag_mcp_server

Standalone RAG service: REST on **:8002** and MCP tools at `/mcp`.

## Responsibilities

- Managed documents (Postgres `rag_service` + MinIO)
- Hybrid / vector retrieval (Qdrant + Neo4j)
- Batch inbox ingest and ontology projection drain (Celery `rag-worker` / `rag-beat`)
- Worker collection search (`search_worker_documents` MCP tool)

## Local run

```bash
# Postgres: create DB once (docker/postgres/02-create-rag-db.sql or createdb rag_service)
export RAG_SERVICE_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag_service
uvicorn services.rag_mcp_server.main:app --port 8002
```

## Migrations (rag_service DB only)

From repo root:

```bash
cd services/rag_mcp_server && alembic upgrade head
```

Platform DB: after cutover, run repo-root `alembic upgrade head` to apply
`0018_drop_rag_tables` (removes document/ingest/ontology tables from
`agentic_runtime`).

## Docker Compose

`docker-compose.yml` defines `rag-mcp-server`, `rag-worker`, and `rag-beat`.
Env template: `services/rag_mcp_server/.env.example`.

## Platform integration

Set on api/worker:

- `RAG_SERVICE_URL` — REST (e.g. `scripts/manual/lark_worker_ingest.py`)
- `RAG_MCP_SERVER_URL` + `RAG_MCP_TOOL_CAPABILITIES` — agent MCP tools

See root `.env.example` for a full `RAG_MCP_TOOL_CAPABILITIES` JSON map.

## Seed profiles (platform vs RAG)

Since PR #21 the demo seed is split in two — the platform DB no longer
has documents/ingest/ontology tables (migration
`0018_drop_rag_tables`) and the platform seed must not write RAG data
anywhere.

| Profile | Command | What it seeds | Stores touched |
| --- | --- | --- | --- |
| `seed` (`setup`) | `docker compose --profile setup run --rm seed` (or `make seed`) | missions + agents + schedules + Postgres demo rows (faults / maintenance / sensor readings / tools / policies / executions) | platform Postgres only |
| `seed-rag` (`seed-rag`) | `docker compose --profile seed-rag run --rm seed-rag` (or `python -m seeds.seed_rag_demo [--wait]`) | demo ontology via the rag REST API (metadata -> entities -> relationships -> projection drain) + the 7 technical documents as `documents.json` in the ingest inbox | rag service (`rag_service` DB + Neo4j via drain) and Qdrant `technical_documents` (via rag-beat) |

Run `seed` FIRST, then `seed-rag`: the `DOCUMENTED_BY` relations
point at the demo documents, and the fault rows they document live in
the platform DB.

### Order (fresh stack)

```bash
# 0. One-time RAG database setup (fresh volume only):
docker compose up -d postgres
docker compose exec postgres psql -U "${POSTGRES_USER:-postgres}" -c "CREATE DATABASE rag_service"
# rag migrations (from repo root; needs RAG_SERVICE_DATABASE_URL):
cd services/rag_mcp_server && alembic upgrade head && cd ../..
# platform migrations (applies 0018_drop_rag_tables):
alembic upgrade head

# 1. Platform seed:
docker compose --profile setup run --rm seed

# 2. RAG seed (starts rag-mcp-server + qdrant via depends_on):
docker compose --profile seed-rag run --rm seed-rag
# Host run instead (rag service on :8002):
#   RAG_SERVICE_URL=http://localhost:8002 RAG_SERVICE_API_KEY="$RAG_SERVICE_API_KEY" \
#     python -m seeds.seed_rag_demo --wait

# 3. Dry-runs (validate without touching any store):
make seed-dry-run
python -m seeds.seed_rag_demo --dry-run
```

### Env per profile

`seed` reads the platform env: `DATABASE_URL` plus `.env.seed`
(`WORKER_LLM_MODEL`, `ADMIN_LLM_MODEL` — model pins for the mission
loader). It reads NO Qdrant/Neo4j variables anymore.

`seed-rag` reads:

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_SERVICE_URL` | `http://localhost:8002` (`http://rag-mcp-server:8002` in compose) | rag service base URL |
| `RAG_SERVICE_API_KEY` | (empty — must be set) | `X-API-Key` for the rag service; same value as `rag-mcp-server` reads from `.env` |
| `QDRANT_URL` | `http://localhost:6333` | only used by `--wait` |
| `QDRANT_COLLECTION` | `technical_documents` | collection the documents land in |
| `RAG_INGEST_INBOX_DIR` | `services/rag_mcp_server/rag/ingest/inbox` (under the repo root) | where `documents.json` is written |

### How the documents get into Qdrant

`seed-rag` does NOT upload documents to the rag service: `POST
/documents` stores a managed document (MinIO + `rag_service`) and does
not embed it, and `POST /internal/lark-worker-ingest` only feeds the
**worker** collection (`lark_worker_documents`). The demo technical
docs belong in `technical_documents`, whose designed path is the inbox
batch: `seed-rag` writes `documents.json` (exact `DocumentRow` shape,
stable ids from `seeds/demo_data.py`) and the rag-beat picks it up on
its next cycle (every `ingest_interval_seconds`, default 1800s).
`--wait` polls Qdrant until the 7 points appear instead of returning
early. Re-running `seed-rag` rewrites the file only when it changed,
and the beat's watermark skips an already-ingested file.

### Verify after seeding

```bash
# Ontology (needs the API key):
curl -H "X-API-Key: $RAG_SERVICE_API_KEY" localhost:8002/ontology/graph/stats
#   -> 17 entity nodes (Asset 5, Building 2, Component 7, Document 3)
#      and the 15 seeded relations (PART_OF 5, HAS_COMPONENT 7,
#      DOCUMENTED_BY 3); derived/inverse edges from the reasoning
#      pass may add more on top of those
curl -H "X-API-Key: $RAG_SERVICE_API_KEY" "localhost:8002/ontology/entities?class=Asset"
#   -> O21, O22, O23, O24, O20
curl -H "X-API-Key: $RAG_SERVICE_API_KEY" "localhost:8002/ontology/search?q=O21"
#   -> the O21 entity with its properties

# Documents (after the beat has fired, or `seed-rag --wait`):
curl localhost:6333/collections/technical_documents | python3 -c "import json,sys; print(json.load(sys.stdin)['result']['points_count'])"
#   -> >= 7
```

### Known gaps (follow-ups, not fixed by the seed split)

- **O20 archived status is lost.** The rag REST API has no `status`
  field on `POST /ontology/entities`, so O20 seeds as `active`
  although the old platform seed marked it `archived`. Needs an
  optional `status` on `OntologyEntityCreate` (rag service).
- **No REST trigger for an inbox batch.** `seed-rag` writes the inbox
  file and waits for rag-beat (up to 1800s). A `POST
  /internal/ingest-batch` endpoint (thin wrapper over
  `ingest_service.run_ingest_batch`, same auth as
  `lark-worker-ingest`) would make the seed synchronous. The MCP tool
  `rag_ingest_batch` runs an inbox pass but is an agent tool, not a
  seed trigger.
- **Pure-compose inbox delivery.** `seed-rag`'s bind mount drops
  `documents.json` into the repo checkout, which a host-run rag-beat
  reads directly. A pure-compose rag-beat reads its image-local inbox
  dir instead — share a named volume `rag-inbox` at
  `services/rag_mcp_server/rag/ingest/inbox` on both `rag-beat` and
  `seed-rag` (one `volumes:` line each) to close that gap.
- **`rag_service` DB is not created by compose.** The postgres service
  only mounts `./docker/postgres` for init scripts;
  `services/rag_mcp_server/docker/postgres/02-create-rag-db.sql` is
  not mounted, so a fresh volume needs the one-time `CREATE DATABASE
  rag_service` in step 0 above.
- **`rag-mcp-server` has no compose healthcheck**, so `seed-rag`'s
  `depends_on` is `service_started`; the seed script polls `GET
  /health` itself (60s).
- **Dead platform seed code.** `seeds/seed_ontology_demo.py` (plus
  `seed_qdrant_demo` / `seed_graph_demo` in `seeds/demo_data.py` and
  `seeds/seed_edge_cases.py`) imports platform `ontology.*` /
  `infra.qdrant_client` / `runtime.retrieval_linking` that PR #21
  moved into the rag service — it cannot even be imported on a
  post-PR-21 checkout. Delete it (and its tests) once `seed-rag` is
  verified live.
