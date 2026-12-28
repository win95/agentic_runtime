# rag_mcp_server

Standalone RAG service: REST on **:8002** and MCP tools at `/mcp`. It owns
the `rag_service` Postgres database, the Qdrant collections and the Neo4j
graph; the platform reaches it over HTTP and MCP only.

| Part | Doc |
| --- | --- |
| Managed documents (Postgres + MinIO, ACL) | `docs/documents.md` |
| Batch ingest from the JSON inbox | `docs/ingest.md` |
| Knowledge graph (Neo4j + state in Postgres) | `docs/ontology.md` |
| Search: vector, hybrid, worker collection | this file |

Three processes: `rag-mcp-server` (REST + MCP), `rag-worker` (Celery:
ingest batch, projection drain) and `rag-beat` (the schedule).

## Run

```bash
export RAG_SERVICE_DATABASE_URL=postgresql+psycopg://postgres:<password>@localhost:5432/rag_service

# Migrations (rag_service DB only). Compose does not run them.
(cd services/rag_mcp_server && alembic upgrade head)

uvicorn services.rag_mcp_server.main:app --port 8002
celery -A services.rag_mcp_server.worker.celery_app worker --loglevel=info
celery -A services.rag_mcp_server.worker.celery_app beat --loglevel=info
```

In compose the three processes are the services `rag-mcp-server`,
`rag-worker` and `rag-beat` of `docker-compose.yml`. A fresh Postgres volume
creates the `rag_service` database by itself
(`docker/postgres/02-create-rag-db.sql`); on an older volume create it by
hand. Read "Known limits" before relying on the container.

Checks that need no store:

```bash
python -m pytest -q tests/ontology services/rag_mcp_server/tests tests/test_rag_mcp_client.py
```

## Configuration

Settings are in `config.py`, env template in `.env.example`. Variable names
are the field names in upper case.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_SERVICE_DATABASE_URL` | local `rag_service` | falls back to `DATABASE_URL` when not set |
| `RAG_SERVICE_API_KEY` | empty | key for REST and `/mcp`; falls back to `API_KEY` only when the variable is absent, not when it is set to an empty string |
| `ENVIRONMENT` | `dev` | with an empty key, `dev` turns auth off and anything else answers 401 |
| `QDRANT_URL` | `http://localhost:6333` | |
| `QDRANT_COLLECTION` | `technical_documents` | default collection |
| `QDRANT_WORKER_COLLECTION` | `lark_worker_documents` | collection behind `search_worker_documents` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | `EMBEDDING_MODEL_INDEX` / `EMBEDDING_MODEL_QUERY` override it per side; both must produce compatible vectors |
| `EMBEDDING_API_BASE`, `EMBEDDING_API_KEY` | empty | default to the LLM provider's values |

A collection is created with the vector size of the index model. Changing to
a model with another size is refused until the collection is deleted and
re-indexed. Tuning values for search start with `RETRIEVAL_` and are listed
in the root `.env.example`.

`/mcp` accepts the key as `X-API-Key` or `Authorization: Bearer`. `/health`
is open.

## MCP tools

| Tool | Does | Capability in the default map |
| --- | --- | --- |
| `rag_hybrid_search` | vector + graph search, at most 6 documents | `documents` |
| `rag_vector_search` | vector search, `limit` 1–50 (default 10) | `documents` |
| `search_worker_documents` | vector search on the worker collection, `limit` 1–10 (default 5) | `worker_rag` |
| `rag_ingest_batch` | one inbox pass | not mapped |
| `rag_project_drain` | one projection drain | not mapped |

The platform only gives agents the tools mapped in
`RAG_MCP_TOOL_CAPABILITIES` (root `.env.example`); an unmapped tool is
denied. It also needs `RAG_MCP_SERVER_URL`, and `RAG_SERVICE_URL` for REST.

A mission can also have documents put in its context before the agent
starts, through the `retrieval_context` hook (`runtime/hooks/builtin.py`,
client in `runtime/rag_mcp_client.py`). It reads `execution.retrieval`:
`sources` (only `documents` exists), `hybrid`, `query_plan`, `collection`,
`doc_limit` (vector mode, default 5) and `max_chars`. No mission in
`seeds/missions/` declares it, and none has the `documents` capability.

## How hybrid search works

Code: `rag/runtime/`; the entry point is `retrieval_live.py`, the retriever
is `retrieval_hybrid.py`.

1. **Seeds.** `retrieval_graph.py` matches the question against the Asset,
   Component, Building and Document keys in Neo4j (exact match scores 1.0, a
   spelling with other separators or diacritics 0.8). The key list is
   refreshed at most once a minute. If Neo4j cannot be read, the list is
   empty: a wrong link is worse than no link.
2. **Candidates.** Qdrant top 40, plus every document linked to a seed or to
   a direct neighbour of a seed. Links come from `node_ids` in the Qdrant
   payload. Expansion is one hop, at most 10 neighbours per relation type
   and 50 nodes.
3. **Cut.** Reciprocal rank fusion (k = 60) of the two rankings keeps 30.
4. **Score.** One fixed formula, no reranker model:

   ```
   final       = 0.50·z(vector) + 0.40·z(graph_score) + 0.10·exact_code_match
   graph_score = 0.45·PageRank + 0.30·z(path) + 0.25·seed_coverage
   ```

   The path term prefers short paths over strong relations (`DOCUMENTED_BY`
   1.0, `HAS_COMPONENT` / `PART_OF` 0.9, `LOCATED_IN` 0.4, `RELATED_TO`
   0.25) and is lowered when the path goes through a busy Building or
   Document. The penalty sits inside the z-scored path term so that one hub
   cannot dominate the result. Weights are in `retrieval_weights.py`.
5. **Rules after scoring** (`retrieval_fusion.py`). A directly linked
   document with a good vector score does not fall below rank 6. A document
   reached only through `RELATED_TO`, or `LOCATED_IN` via a hub, does not
   enter the top 3.
6. **Fallback.** No seed, no neighbour, or Neo4j down: the graph score is
   dropped and vector and exact match share the weight. The trace says
   `graph_missing: true`, which does not by itself mean Neo4j is down. A
   Qdrant error is returned as an error, never as an empty result.

With `query_plan: true`, `retrieval_query_plan.py` first scores the intent
and checks whether the vector result looks weak: top score below 0.35, gap to
the second below 0.15, or no seed. Only then does it call the chat model, to
split a multi-part question or write up to 3 paraphrases. A paraphrase that
loses or adds an entity, fault code or number is dropped. Results of all
variants are averaged and ranked by the same formula. Intent is only logged;
nothing routes on it. The plan is also what adds graph facts to the result.

The hook then builds the context with `runtime/retrieval_context.py`: 3,000
tokens in total, 200 of them for at most 20 graph facts, whole chunks only.

**Why it is built this way.** The graph is curated, so fixed Cypher and exact
key matching are enough, and the model never writes Cypher. A formula can be
read in the trace, and costs no model call per query. Expansion is behind a
check because each variant costs a model call and another full search.

Fault codes are not graph entities, so a question that names only a fault
code is answered by the vector side and the exact match.

## Measuring search quality

`rag/runtime/retrieval_harness.py` has `run_retrieval_eval(retriever, cases)`
and `format_results_table(result)`: recall, nDCG, precision and MRR, with
optional MLflow logging. There is no golden set in the repo, so pass `cases`
yourself; `validate_golden_set` shows the expected fields. The weights and
thresholds above are therefore starting values that have not been tuned on
real questions.

## Worker collection from Lark

`scripts/manual/lark_worker_ingest.py` calls
`POST /internal/lark-worker-ingest`: it reads Lark Bases, Docs or a wiki
space, stores each item as a service-owned managed document, cuts it into
chunks of up to 8,000 characters and embeds them into the worker collection.
Unchanged items are skipped; a new version replaces the old chunks.

```bash
python scripts/manual/lark_worker_ingest.py --wiki-space <space_id>
python scripts/manual/lark_worker_ingest.py --base <app_token> --table <table_id>
python scripts/manual/lark_worker_ingest.py --ingest-only   # re-embed from the store
```

## Demo data

```bash
python -m seeds.seed_rag_demo --dry-run   # validate, touch nothing
docker compose --profile seed-rag run --rm seed-rag
# or from the host:
RAG_SERVICE_URL=http://localhost:8002 python -m seeds.seed_rag_demo --wait
```

It creates the demo graph over REST (17 entities, 15 relations), then writes
7 documents to the ingest inbox as `documents.json`. The next batch embeds
them, up to `INGEST_INTERVAL_SECONDS` later; `--wait` polls Qdrant until they
appear. It reads `RAG_SERVICE_URL`, `RAG_SERVICE_API_KEY` (or `API_KEY`),
`QDRANT_URL`, `QDRANT_COLLECTION` and `RAG_INGEST_INBOX_DIR`. The platform
seed (`make seed`) is separate and writes no RAG data.

```bash
curl -H "X-API-Key: $RAG_SERVICE_API_KEY" localhost:8002/ontology/graph/stats
curl -H "X-API-Key: $RAG_SERVICE_API_KEY" "localhost:8002/ontology/entities?class=Asset"
curl localhost:6333/collections/technical_documents
```

Before the documents are ingested the graph has Asset 5, Building 2,
Component 7 and Document 3; ingest adds the other 4 Document nodes.

## Known limits

- **The image cannot embed or reach MinIO.** The `Dockerfile` copies
  `services/` and `runtime/`, but the embedding factory and the MinIO client
  import `infra`, and `requirements.txt` has no `langchain-openai`. In the
  container this breaks every search, document ingest, document
  upload/download and the MinIO inbox. The ontology API and drain work. Run
  the service from the repo's venv until the image is fixed.
- **The pre-retrieval hook gets no documents.** The MCP client returns a list
  of content blocks and `_parse_tool_result` in `runtime/rag_mcp_client.py`
  only accepts a dict or a string, so a good answer is treated as an error
  and the block says `unavailable`. Agents calling the tools directly do not
  go through this function.
- **Search does not check document ACLs.** Every caller sees every chunk.
- **The compose inbox is not shared.** `seed-rag` writes to the repo
  checkout, while `rag-worker` reads the copy inside its image.
- Returned content is cut to 4,000 characters, half of a full worker chunk.
- Multi-part detection, intent and the prompts are English and written for
  elevator maintenance; Vietnamese questions mostly skip them.
- The key list takes at most 200 keys per entity type.
- `RETRIEVAL_DEFAULT_TIMEOUT_SECONDS` does not limit the expansion query, so
  a slow Neo4j slows the search.
