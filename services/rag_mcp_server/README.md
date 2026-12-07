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