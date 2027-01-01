# Ontology — Neo4j holds the objects, PostgreSQL holds the state

The knowledge graph belongs to the RAG service (`services/rag_mcp_server`,
port 8002). Paths below are relative to `services/rag_mcp_server/rag/`.

| Store | Holds | Used for |
| --- | --- | --- |
| **Neo4j** | nodes, edges, properties, class definitions, derived edges | every object read and write |
| **PostgreSQL ("L1")**, database `rag_service` | identity, `status`, `version`, trace ids, projection queue | idempotency, knowing *that* something changed, repairing drift |

L1 has no object properties, so it cannot rebuild Neo4j: **back Neo4j up**.
L1 also cannot tell what an object looked like before a change.

## Model

**Identity.** An entity is `(entity_type, entity_key)`, a relationship is its
type plus both endpoints. Keys are at most 200 characters and must not
contain `:` or control characters, because refs such as
`rel:PART_OF:Asset:O21:Building:building-B1` are split on `:`. Status is
`active`, `archived` or `deleted`; the last two remove the object from Neo4j.

**Classes and relations are data in Neo4j**, edited through the API and
cached for 60 seconds (`ontology/metadata/store.py`):

- `OntologyClass`, with `SUBCLASS_OF` between classes (cycles are refused)
- `ObjectProperty`: `domain`, `range` (a class id or `any`), `inverse_of`
- `DataProperty`: `domain`, `datatype`, `required`

When no class is defined, the built-in list in `ontology/canonical/schema.py`
applies: `Asset`, `Building`, `Component`, `Document` and `PART_OF`,
`HAS_COMPONENT`, `LOCATED_IN`, `RELATED_TO`, `DOCUMENTED_BY` (Asset →
Document).

**Validation** (`ontology/metadata/validate.py`) runs before each write. The
class and relation must be defined; endpoints must fit domain and range,
subclasses included; property types must match and required ones be present.
Unknown properties are refused once the class has at least one property
defined. An endpoint that does not exist yet is not checked.

**Rules** (`ontology/reasoning/`):

| Rule | Effect |
| --- | --- |
| R1 subclass | asking for a class also returns its subclasses; computed at query time |
| R2 inverse | writing `PART_OF` derives `HAS_COMPONENT`, and the reverse |
| R3 transitive | A `PART_OF` B and B `PART_OF` C derive A `PART_OF` C |

R2 and R3 store derived edges in Neo4j with `derived=true`, `rule` and
`base_ref`. They are replaced when their base edge changes, and L1 does not
know them. The rules are fixed in `ontology/reasoning/rules.py`: changing
`inverse_of` in the metadata does not change what is derived. After changing
a rule in code, call `POST /ontology/reasoning/recompute`.

## Writing

The API, ingest and the demo seed all write through `OntologyWriteService`
(`ontology/canonical/write_service.py`):

1. Validate.
2. Return early if nothing changed: the same `source_event_id` was already
   applied (`replay`), or the properties equal the node's (`noop`).
3. Write Neo4j, including derived edges. On error stop; L1 is untouched.
4. Write the L1 state row and queue the object for the drain.

There is no transaction across both stores. If step 4 fails, the object is
already in Neo4j and repeating the same write adds the missing L1 row. When
Neo4j is down, writes and object reads fail.

`properties=None` keeps the current properties, a dict replaces them all.

## Drain

Each write leaves a `pending` row in `ontology_projection_state`. The drain
(`ontology/projection/engine.py`) makes Neo4j match the L1 status and
version, and removes archived or deleted objects.

An object that L1 calls active but Neo4j has lost cannot be recreated: the
row goes `dead` at once and is logged. Other errors are retried until
`PROJECTION_MAX_ATTEMPTS`, then the row goes `dead`. A dead row is not picked
up again until the object is written again. For a lost object, restore it
from the Neo4j backup or write it again with its full properties.

| Trigger | How |
| --- | --- |
| Schedule | `rag-beat` + `rag-worker`, every `PROJECTION_DRAIN_INTERVAL_SECONDS` |
| REST | `POST /ontology/internal/project-drain` |
| MCP | `rag_project_drain` |

The result has `processed`, `errors`, `dead`, `claimed`, `pending` and
`dead_total`. With Neo4j down it reports `detail: "neo4j_unhealthy"` and
claims nothing.

## API

All endpoints need `X-API-Key` (`RAG_SERVICE_API_KEY`). An invalid class,
relation or key is **400**, a limit or depth out of range **422**, a store
that cannot be reached **503**. Router: `app/routers/ontology.py`.

**Objects**

| Endpoint | Notes |
| --- | --- |
| `GET /ontology/entities?class=&include_subclasses=&limit=` | subclasses included by default; limit 100, max 500 |
| `GET /ontology/entities/{type}/{key}` | 404 when missing or inactive |
| `GET /ontology/entities/{type}/{key}/relationships` | direct neighbours; limit 50, max 200 |
| `GET /ontology/entities/{type}/{key}/knowledge` | documents linked by `DOCUMENTED_BY` or `RELATED_TO` |
| `POST /ontology/entities` | create, or replace the properties of an existing entity |
| `PATCH /ontology/entities/{type}/{key}` | replaces **all** properties; `{}` clears them |
| `DELETE /ontology/entities/{type}/{key}` | status `deleted`, node and its edges removed |
| `POST /ontology/entities/{type}/{key}/validate` | check only, writes nothing |
| `POST /ontology/relationships` | create or update |
| `DELETE /ontology/relationships?type=&source_type=&source_key=&target_type=&target_key=` | 404 when the edge is not in Neo4j |

**Graph queries**

| Endpoint | Notes |
| --- | --- |
| `GET /ontology/graph?root_type=&root_key=&depth=&limit=` | depth 2, max 3; at most 200 rows |
| `GET /ontology/traverse?...&rel_types=` | same, filtered by relation on every hop, at most 500 rows; `rel_types` repeats or is comma-separated |
| `GET /ontology/search?q=&limit=` | text contained in `id` or `name`; scans the graph, no index |
| `POST /ontology/query` | Cypher: `{"cypher", "params", "limit", "timeout_seconds"}`, read only: Neo4j runs it in a READ transaction, and loading files or URLs, procedures other than `db.labels`, `db.relationshipTypes`, `db.propertyKeys`, `db.schema.*`, and `\u` escapes are refused. 400 = refused, wrong or too slow |
| `GET /ontology/schema`, `GET /ontology/graph/stats` | definitions and constraints; counts |

**Definitions and rules**

- `/ontology/classes`, `/ontology/object-properties`,
  `/ontology/data-properties`: `GET` and `POST` on the list; `GET`, `PATCH`
  and `DELETE` on `/{id}`. A class with subclasses or instances, or a
  relation in use, cannot be deleted.
- `POST /ontology/classes/{id}/subclasses` with `{"parent_id"}`, and
  `DELETE /ontology/classes/{id}/subclasses/{parent_id}`.
- `GET /ontology/reasoning/rules`,
  `GET /ontology/reasoning/derived?entity_type=&entity_key=&limit=`.
- `POST /ontology/reasoning/recompute` with `{"entity_type", "entity_key"}`
  or `{"all": true}`.

## Configuration

| Variable | Default |
| --- | --- |
| `NEO4J_URI` | `bolt://localhost:7687` |
| `NEO4J_USERNAME` / `NEO4J_PASSWORD` | `neo4j` / `changeme` |
| `NEO4J_DATABASE` | `neo4j` |
| `GRAPH_DATABASE_BACKEND` | `neo4j` (the only accepted value) |
| `PROJECTION_DRAIN_INTERVAL_SECONDS` | `60` |
| `PROJECTION_DRAIN_BATCH_SIZE` | `32` |
| `PROJECTION_MAX_ATTEMPTS` | `5` |

## Run and check

Start the service, apply its migrations and load the demo graph as described
in `services/rag_mcp_server/README.md`. Then:

```bash
H="X-API-Key: $RAG_SERVICE_API_KEY"; U=http://localhost:8002/ontology
curl -H "$H" $U/graph/stats                                  # derived_edges > 0
curl -H "$H" $U/schema                                       # classes with descriptions
curl -H "$H" "$U/reasoning/derived?entity_key=O21"
curl -X POST -H "$H" $U/internal/project-drain               # pending 0, dead_total 0

# Without any store (fake Neo4j):
python -m pytest -q tests/ontology
```

## Known limits

- `POST /ontology/query` refuses words such as `SET` or `DELETE` even inside a
  text value. Pass such values in `params`.
- Anyone with the API key can edit classes and relations.
- The API has no `status` field, so entities can be created only as active.
- Unique-key constraints exist only for the four built-in classes.
