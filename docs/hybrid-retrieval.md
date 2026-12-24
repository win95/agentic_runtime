# Hybrid retrieval — design AS BUILT (Phases 0–5)

Research report:
`~/workspace/research_notes/hybrid-vector-graph-retrieval-20261114-0430/report.md`
Per-phase working docs (phase0–phase5: golden set + harness,
link + fused rerank, PPR + coverage + hub, gated expansion + LTR
logging, QueryPlan, live wiring) were removed in the 2026-11-29
repo cleanup — everything still true is in this document; the
originals (with their HISTORICAL, non-reproducible fake-setup
numbers) stay readable with
`git show 48093a4:docs/hybrid-retrieval-phase<N>.md`. Short
Vietnamese summary: `docs/features/hybrid-retrieval.md`. Pilot
mission: `fault_analysis` (archived 2026-11-27, see `archive/`).

This document is the consolidated as-built record. Where it
disagrees with the research report, **this document wins** — it
describes what the code actually does, including the locked
decisions that overruled the report's defaults (no cross-encoder,
no BM25, the 0.50/0.40/0.10 fusion). Do not quote the report's
§4.7 weights (0.50 ce / 0.30 graph / 0.15 vec / 0.05 exact) as
the system's weights: there is no cross-encoder, so the system
runs the adapted formula in §3 below.

Status: **the fake eval setups are REMOVED (2026-11-14, user option
B — delete the fakes entirely).** `runtime/retrieval_baseline.py`,
`runtime/retrieval_blurred.py`, `scripts/eval_retrieval.py` and
`scripts/eval_retrieval_phase1..4.py` are deleted, as are the
`make eval-retrieval-phase0..4` targets. The only retrieval eval
left was the live one, `scripts/eval_retrieval_live.py`
(`make eval-retrieval-live`). **Removed 2026-12-24:** its imports
broke when RAG moved to `services/rag_mcp_server` and its default
golden set was already deleted; the eval logic
(`run_retrieval_eval`, `format_results_table`) remains in
`services/rag_mcp_server/rag/runtime/retrieval_harness.py` and needs
a new golden set.
The single factory is now `build_hybrid_retriever` (the old
`build_live_hybrid_retriever` name does not survive — §6b).
**All fake-setup numbers in §8 are HISTORICAL measurements:**
kept as a record, clearly marked, and NOT reproducible in this
tree — the evals that produced them no longer exist. No live
numbers exist yet: there is no Qdrant/Neo4j in this VM and
`EMBEDDING_MODEL` is set by the user in his own `.env` on his
machine. `search_documents` is untouched in all six phases. The
`retrieval_context` hook and the `knowledge_retrieval` capability
node gained the opt-in hybrid wiring in §12 (2026-11-14,
`fault_analysis` only, `hybrid: true`, `query_plan: false` by
default) — without the flag, no mission's behaviour changes.
The opt-in wiring follow-up is §12; the live
checklist is §11.

## 1. Pipeline (one query)

```
question
  │  Phase 4 (QueryPlan — §6a): link (gazetteer, incl. normalised
  │  variants) + intent (fusion-style, deterministic) ALWAYS;
  │  then the single gate (Phase 3 rule) decides whether the
  │  expensive parts run: decomposition (sub-questions first) or
  │  paraphrase variants (≤3, guardrail-checked, HyDE excluded).
  │  A gated-off plan carries intent + links as-is, no variants.
  ▼
  Phase 3 (gated — §6): detect multi-part → decompose (≤3 sub-questions),
  else gate on vector confidence / gazetteer miss → paraphrase (≤3 variants).
  Each variant is retrieved like the original; rows are merged (mean)
  and reranked by the same fusion. No expansion by default.
  ▼
vector arm:  Qdrant top-40 dense (real LiteLLM embeddings only —
             there is no fake embedding path anymore)
graph arm:   gazetteer seeds (§4) → Neo4j 1-hop expansion (§5)
             → every doc linked to a seed or a 1-hop neighbour
candidates:  vector top-40 ∪ graph-linked docs, deduped by chunk_id,
             provenance kept per candidate (arms: vector / graph)
pre-fusion:  RRF (k=60) over vector rank + graph rank → top-30
rerank:      deterministic fusion (§3) → guardrails (§3) → top-6
context:     assemble_context (§7) — 3,000-token budget, best-first,
             ≤20 verbalised triples, never raw JSON
```

## 2. Vector-to-graph linking (Phase 1)

Every Qdrant point carries `document_id`, `chunk_id`,
`node_ids[]` (+ `asset_id` / `component_id` / `building_id`
where known) in its payload. Coverage on the demo corpus: **7/7
= 100%** (target ≥80%, enforced by `seeds/demo_data.py::validate()`).
`upsert_documents` passes extra payload keys through, so the seed
path just attaches them; the ingest path fills missing links
(`with_document_links`); existing points are backfilled
payload-only, no re-embedding, by
`infra.qdrant_client.backfill_document_links()` (idempotent; the
one-off `scripts/backfill_qdrant_links.py` wrapper was removed).

`DOCUMENTED_BY` direction (locked): **Asset → Document** (the
asset is documented by the document), per the report's §4.2
direction note. Distance features (G1/G2) are computed on the
underlying undirected graph; the relation weight carries the
semantics. Grounded link table: `runtime/retrieval_linking.py::
DOCUMENT_LINKS`. Deliberate asymmetry: `doc-motor-overheat`
links to O21 / motor-M2 only — never to O22 / motor-M3 — even
though the remedy text fits O22's fault (golden case M05).

## 3. Fusion — the exact formula as built (Phases 1–2)

Per-candidate §4.1 features (G3 is the relation weight inside
G2; G9 is the exact-code feature):

| # | Signal | Definition as built |
|---|---|---|
| G1 | Min hop distance | 0 = linked entity IS a seed; 1 = 1-hop neighbour; None = unreachable within 1 hop |
| G2 | Best-path score | max over paths of `∏ w_rel × 0.6^hops`, §4.2 weights (DOCUMENTED_BY 1.00, HAS_COMPONENT/PART_OF 0.90, LOCATED_IN 0.40 / 0.15 via hub, RELATED_TO 0.25) |
| G4 | Entity-type match | +1 link to a seed component/asset, −1 link to a *different* component/asset, else 0 |
| G5 | Direct link | 1 = linked to a seed, 0.5 = linked to a 1-hop neighbour, 0 else; + `n_seeds_linked` |
| G6 | Seed coverage | \|{seeds within 2 hops}\| / \|S\|, raw [0, 1] (NOT z-scored) |
| G7 | PPR | Personalized PageRank, pure-Python power iteration, `restart_prob = 0.5`, seeds weigh `confidence × specificity` (spec = 1 / docs containing the seed); **log → min-max to [0, 1], NOT z-scored**; a document's PPR is its document node's score |
| G8 | Hub penalty | `log(1 + degree)` of the best path's transit node, ONLY when the transit node is a Building / generic Document; lives INSIDE the path term (`HUB_LAMBDA = 1.0`), so it saturates at z = −2 and can never dominate the fusion |
| G9 | Exact code match | 1 if a code the question names appears verbatim in the doc's title/content |

Phase 1 graph score (G1/G2/G4/G5):

```
graph_score = clip(path_score + 0.10*G4 + 0.10*(G5_direct − 0.5)
                   + hop_adj + 0.02*min(max(n_seeds_linked − 1, 0), 2),
                   −0.3, 1.2)
# hop_adj: G1 0 → +0.05, 1 → 0, None → −0.05. Floor −0.3 (not 0):
# a G4 mismatch must score BELOW an unlinked doc.
```

Phase 2 full graph score (locked):

```
path_term   = graph_score − 1.0 * g8_hub
graph_score = 0.45 * minmax_log(PPR) + 0.30 * z(path_term) + 0.25 * coverage
# z = per-query z-score clipped to [−2, 2]; w_ppr=0 is the PPR ablation
# (no renormalising — path:coverage stays 0.30:0.25).
```

Outer fusion (no cross-encoder — the "reranker" IS this formula):

```
z(x)  = per-query z-score, clipped to [−2, 2] (std 0 → z = 0)
final = 0.50 * z(vec) + 0.40 * z(graph_score) + 0.10 * exact
```

Guardrails (hard post-fusion rules, applied after the weighted sum):

1. **Direct-link floor:** direct=1 and vec in the top half of the
   fused 30 can never fall below rank 6 (swap with the lowest-ranked
   non-qualifying doc in the top-6, so one qualifier never displaces
   another).
2. **Generic-path cap:** a candidate whose best path uses ONLY
   `RELATED_TO` (or only `LOCATED_IN` through a hub) can never
   enter the top-3.
3. **Graph-missing fallback:** no seeds linked, or expansion empty
   → `graph_score = 0` for all, weights renormalise to vec 0.833 /
   exact 0.167, query flagged `graph_missing=true`. Vector-only,
   never a failure.
4. **Per-document cap:** at most 2 chunks from the same
   `document_id` in the final 6.

Ties break toward the stronger graph score, then the stronger
vector score, then doc_id.

## 4. Seeds — gazetteer first (Phase 1)

Deterministic exact match on the demo vocabulary: asset codes
(`O21`), component codes (`motor-M2`, `door-sensor-DS1`, …),
building codes, document ids, fault codes (`F-204` → O21 +
motor-M2, grounded in `FAULTS`), and the unambiguous component
names "door sensor" → DS1, "brake" → BK1. Bare "motor" /
"controller" are ambiguous (M2/M3/M0, C1/C2) and deliberately
NOT mapped. Codes are normalised to the ontology key spelling.
No LLM, no embedding similarity in the seed linker. Seed-linking
miss rate is the single best predictor of graph-signal failure —
it is the Phase 3 gating trigger "gazetteer_miss" (§6).

## 5. Traversal contract (Phases 1–2)

- Depth: **1 hop** over the allowlist `DOCUMENTED_BY /
  HAS_COMPONENT / PART_OF / LOCATED_IN / RELATED_TO`.
- Fan-out: **≤10 neighbours per (seed, relation type)**,
  **≤50 nodes total** per query; both caps deterministic
  (neighbours sorted by key) and truncation is reported
  (`expansion_truncated`), never silent.
- Hub: a node with degree > 50 is a hub; `LOCATED_IN` through a
  hub weighs 0.15, not 0.40; hub transit is penalised per G8 (§3).
- Timeout: 150 ms Neo4j budget; any store error / timeout
  degrades to an empty expansion → guardrail 3 (vector-only).
- Live path: the existing `ontology/knowledge/graph_query.py::
  neighbors` (`expand_via_graph_query`) — no new Cypher.
- PPR runs once per query over the candidate subgraph (≤~200
  nodes by design); seed specificity counts come from the
  injected `doc_counts` — on the live path the real corpus
  counts via `count_documents_per_node` (§6b); when no counts
  are supplied they default to `{}` (maximally specific).
  On the live path PPR / coverage / hub run over the
  live adjacency (§6b). There is no demo adjacency anymore.

## 6. Expansion — gated multi-query + decomposition (Phase 3)

Off by default. Expansion lives in ONE place now:
`HybridRetriever.retrieve(question, query_plan=plan)`
(`runtime/retrieval_hybrid.py`) — the old Phase 3 wrapper
(`ExpandedRetriever` / `build_expanded_retriever`) duplicated
that logic and was deleted 2026-11-16. When nothing triggers,
the base ranking is returned untouched.

**Gating** (deterministic, on the PRE-fusion candidate rows).
Expand iff top-1 vector score < `LOW_TOP1_VEC = 0.35`, OR
top-1/top-2 margin < `SMALL_MARGIN_VEC = 0.15`, OR gazetteer
miss (no exact code match). Thresholds are fake-BoW cosine
values — re-tune live (§9.4). Limit: gating sees the vector arm
only; A01/A04 (confident vector top-1, weak post-fusion rank)
do not expand.

**Multi-query:** ≤3 paraphrases via a pluggable generator
callable. Default live implementation calls the chat model
(`runtime/llm_factory.build_chat_model`, lazy build) with a
constrained few-shot prompt ("paraphrase only; do not add facts
or asset names not in the question"). Verified only with the
deterministic stub generators in tests (no live LLM in
this VM) — the fake evals that also used them are deleted
(§8 note).

**Decomposition:** ONLY on detected multi-part questions.
Detection is a deterministic heuristic: ≥2 distinct asset codes,
≥2 distinct fault codes, a comparison word, or ≥2 wh-words AND
≥2 codes. Documented limits: misses M06 (second part names no
code); over-triggers on multi-hop questions naming asset +
component + fault (M01–M04); "List all …" aggregates are not
decomposed; the stub splitter cannot split "Both X and Y" /
"Compare X with Y" wordings (live LLM generator is the fix).
Sub-questions go through the same pluggable generator interface
and the same merge + fusion. Never decompose single-hop lookups.

**Merge:** per candidate, vec/graph = MEAN across original +
variants, exact = MAX, §4.1 features from the highest-graph
variant row; provenance = variants whose fused top-6 contained
it. Mean (not max) is deliberate — prototyped: max-merge
regressed blurred nDCG@6 0.958 → 0.957, mean-merge held it.
Merged set reranked by the same fusion (§3). Per-variant
retrieval overlap (top-6 Jaccard vs base, candidate Jaccard) is
logged per query.

## 6a. QueryPlan — link + intent + the single gate (Phase 4)

`runtime/retrieval_query_plan.py::build_query_plan` wraps the
Phase 3 machinery in one per-question object. Linking
(gazetteer, §4, now with Worker A's normalisation: diacritics
and separator variants at confidence 0.8) and intent scoring
(`runtime/retrieval_intent.py::score_intents`, six intents,
`final = 0.50·z(vec) + 0.30·graph + 0.20·exact`, deterministic,
no LLM — inputs are INJECTED (`embeddings`, `asset_data`,
`doc_links`, `vocabulary`); with no embeddings the vector
signal is 0 for every intent and graph + exact carry the
score) run ALWAYS; the Phase 3 gate then decides whether the
expensive parts run. A gated-off plan carries the scored intent
+ linked nodes as-is, no variants, `fallback_reason="confident
— no expansion"`. **Difference from Phase 3:** the gate is
single — a confident multi-part question no longer decomposes
(C02/C03/C05, M07 pass through untouched, intent intact),
where Phase 3 decomposed regardless of confidence. When the
gate opens, decomposition takes precedence over paraphrasing,
as in Phase 3. No retriever → gating falls back to
gazetteer-miss-only. No seeds → `fallback_reason="no confident
link"`, no rewrite variants ever.

Rewrite guardrails (`check_rewrite_variants`, pure checks):
(a) preservation floor — variant links to all original seeds,
keeps every fault code (`FAULT_CODE_RE`) and every
number-with-unit (`NUMBER_RE`, both imported, not copied);
(b) drift cap — variant seeds ⊆ original seeds ∪ 1-hop
neighbourhood, and no new fault code / number-with-unit;
(c) no seeds → all variants dropped; (d) cap ≤3. HyDE is
explicitly excluded. The seam is
`HybridRetriever.retrieve(question, query_plan=None)`: with a
plan it uses the plan's seeds and its sub-questions / variants
(merged via the Phase 3 merge path); without a plan it is
byte-identical to Phases 1–2. Golden-set intent labels are
deliberate per-case judgements of the question's ASK (never
copied from `query_type`; unanswerable cases are labelled by
their ask, never `unanswerable`).

## 6b. Live wiring — real sources under the same formula (Phase 5)

Phase 5 changes NO scoring, weight, guardrail or gating
threshold — it replaces the data sources under the formula so
the same retriever can run against the real stores. Full
detail: `git show 48093a4:docs/hybrid-retrieval-phase5.md`.

* **Factory** —
  `runtime/retrieval_hybrid.py::build_hybrid_retriever`
  (renamed from `build_live_hybrid_retriever` in the
  2026-11-14 fake removal — the old name does not survive;
  this is THE factory, there is no other) builds query-only
  embeddings from
  `settings.resolved_embedding_model_query`
  (`EMBEDDING_MODEL_QUERY` falling back to `EMBEDDING_MODEL`),
  the real Qdrant client via `get_client()`, passes
  `use_live_graph=True` with `graph_store=None` (resolved
  lazily from `ontology/projection/provider.py::get_graph_store`),
  and refreshes the dynamic gazetteer best-effort. No
  connections at construction. Fail-fast: empty `QDRANT_URL`
  → `RuntimeError`; missing embedding config → `ValueError`
  from `require_embedding_config`. Error contract: graph-store
  failure → `graph_missing` → pure-vector fallback; Qdrant
  failure → `RuntimeError` naming Qdrant, propagated, never
  swallowed into empty results.
* **Real-source replacement** — `HybridRetriever` gains
  optional `doc_counts`, `doc_texts`, `doc_links` kwargs, each
  a precomputed dict or a callable, resolved lazily (once,
  cached, on first query). The factory is the only
  constructor contract that matters (below): `HybridRetriever`
  itself REQUIRES `embeddings` + `client` (both raise
  `ValueError` when `None` — there are no default embeddings
  and no default client), and requires `adjacency` unless
  `use_live_graph=True` with a `graph_store` (then the
  substrate is built live per query and the placeholder is
  `{}`). **Doc sources default to EMPTY** — when a source is
  not supplied there is no demo-table fallback: counts /
  links resolve to `{}`, texts to no text feature (exact 0).
  The factory supplies callables over
  `infra/qdrant_client.py::count_documents_per_node`,
  `get_document_links`, `get_document_payloads` (one shared
  scroll, limit 100, `with_payload=True`, payload `node_ids`;
  batched `retrieve` with the same uuid5 point-id scheme as
  `upsert_documents`). The third leg, `doc_links`, exists
  because the graph arm built its doc ids directly from the
  demo `DOCUMENT_LINKS` table — without it the live graph arm
  could never find a non-demo doc. Empty store → counts /
  links `{}`, missing texts → no text feature (exact 0),
  never a crash.
* **Live adjacency** — on the live path, PPR (G7), coverage
  (G6) and hub (G8) run over `build_live_adjacency` (seeds +
  1-hop expansion nodes + their 1-hop neighbours, via
  `graph_query.neighbors` depth 1, only `ALLOWED_RELATIONS`,
  ≤200 nodes, one shared 0.15 s wall-clock budget checked
  before every `neighbors()` call, partial adjacency on
  timeout, store error raises). On build failure / empty
  build with a successful expansion, the retriever falls back
  to `build_expansion_adjacency` (seeds + expansion nodes +
  seed→node edges — real data, partial) — **never the demo
  adjacency on the live path**. The trace gains
  `graph_adjacency_source` (`"live"` / `"expansion-only"`)
  and `graph_adjacency_nodes` on the live path only. Empty
  expansion → the existing `graph_missing` path.
* **Dynamic gazetteer** —
  `ontology/knowledge/graph_query.py::list_entity_keys`
  (`MATCH (n:Label) RETURN DISTINCT n.id`, `_label`
  validation, 1..200 cap, sorted) feeds
  `runtime/retrieval_graph.py::refresh_gazetteer_codes`,
  which fetches Asset / Component / Building / Document keys,
  commits only on full success, and returns e.g.
  `{"assets": n, …, "source": "ontology"}`. In-memory cache
  only, no TTL, no beat job; a second refresh replaces
  wholesale. **There is no demo mode anymore** (removed with
  the fakes, 2026-11-14): `gazetteer_seeds` reads ONLY the
  dynamic cache — before any refresh, or after a failed one,
  the cache is empty and it returns `[]` (fails closed).
  Only cached dynamic keys link. A failed refresh clears any
  earlier good cache, returns
  `{"source": "unreachable", …zero counts…}`, and never raises
  — **a wrong link is worse than no link**. Fault codes are
  NOT fetched (no Fault entity type;
  `FAULT_CODE_LINKS` stays demo-grounded): a fault code links
  nothing. **Fault-code-only queries are vector-only BY DESIGN**
  (2026-11-16): Fault / Maintenance / Sensor are not canonical
  entity types (v1: Asset, Building, Component, Document — see
  `ontology/canonical/schema.py`), so a question naming only a
  fault code (e.g. "F-204") has no graph seeds and the graph arm
  contributes nothing; the vector arm + exact match carry it.
  Making Fault a 5th canonical type is an open Phase 0 ontology
  decision, not a retrieval bug. Matching reuses the Phase 4
  normalisation (verbatim 1.0, separator / diacritics variant
  0.8, 1.0 twin wins dedup). `clear_gazetteer_codes()` empties
  the cache — the gazetteer then links nothing until
  refreshed (it no longer "returns to demo mode": there is no
  demo mode to return to).
* **Live eval (removed 2026-12-24, see the status note)** —
  `scripts/eval_retrieval_live.py` (`make eval-retrieval-live`, flags `--tracking-uri` / `--output` /
  `--golden-set`): preflight → store-inventory preamble →
  live plain-vector baseline → live hybrid via
  `build_hybrid_retriever()`, both through
  `run_retrieval_eval` + `format_results_table`. No grid
  search. The verdict uses the Phase 1 exit criterion but is
  INFORMATIONAL — exit 0 once the eval completes, even on
  FAIL. Preflight `preflight_live_stores()` fails fast with
  exit code 2 via `LivePreflightError` on (i) embedding config
  (message names the `.env` step) and (ii) Qdrant unreachable
  / collection missing / empty (message names Qdrant + the
  seed step); (iii) Neo4j degrades to vector-only with a
  warning, never hard-fails.

No new dependencies, no new env vars (`QDRANT_URL` /
`NEO4J_URI` / `EMBEDDING_MODEL` already exist and are already
documented in `.env.example`).

## 7. Context assembly (Phase 1, report §5)

`runtime/retrieval_context.py::assemble_context` — 3,000-token
budget with a ~200-token / ≤20-triple graph reserve; best-first
fill by `final` score (never by source); dedup by chunk_id then
near-dup text hash; ≤2 chunks per document; truncate the
lowest-ranked first, never mid-sentence on the top-1 chunk
(chunks are dropped whole); triples verbalised one short sentence
per fact, template per relation type, source doc id in brackets,
NEVER raw JSON; two blocks (`## Relevant documents`,
`## Related facts from the asset graph`). Token counting is
`chars / 4` (`estimate_tokens`) — an approximation, no tokenizer
dependency; re-measure with the real tokenizer live (§9.7).

## 8. Evaluation — what was measured, and the honest verdicts

> **HISTORICAL — fake-setup numbers, NOT reproducible.**
> Every number in this section was measured on the
> deterministic BoW / code-blurred fake setups (fake
> embeddings + fake Qdrant client + demo adjacency). Those
> fakes were deleted 2026-11-14 (user option B) along with
> the eval scripts that produced the numbers
> (`scripts/eval_retrieval.py`,
> `scripts/eval_retrieval_phase1..4.py`,
> `make eval-retrieval-phase0..4`). The numbers are kept here
> as a record of what the design proved on the demo corpus —
> do NOT re-run them, do NOT quote them as live retrieval
> quality, and do NOT tune against them. The live eval
> (`make eval-retrieval-live`, §6b) was removed on 2026-12-24.

Golden set `scripts/golden_set_fault_analysis.json` (version
`phase0-v1`, 36 cases: lookup 12, multi-hop 8, comparison 6,
aggregate 4, unanswerable 6; 4 sibling-confusion cases), grounded
in `seeds/demo_data.py`. Harness `runtime/retrieval_harness.py`
(MLflow experiment `agentic-runtime-retrieval`, never raises).
Metrics: Recall@6 / Recall@20, nDCG@6, MRR, Precision@6 (Phase
3). Unanswerable cases are excluded from the means. All numbers
below are FAKE-setup numbers (BoW fake / code-blurred fake,
which drops every digit-bearing token — a harsher blur than any
real embedding model). Two fake setups exist because the BoW
fake saturates and the graph arm cannot beat it.

| Phase | Setup | Baseline → hybrid (nDCG@6) | Headline |
|---|---|---|---|
| 1 | blurred | 0.906 → 0.942; sibling 0.908 → 1.000 | Graph repairs code-blindness; M08 still wrong |
| 2 | blurred | 0.942 → 0.958; multi-hop 0.954 → 1.000 | Hub penalty fixes M08; PPR ablation delta +0.003 |
| 3 | blurred | 0.958 → 0.958 (expansion off → on) | **No measurable gain; expansion value unproven on this corpus** |
| 3 | BoW | 0.958 → 0.965; gated 0.917 → 0.936 | Only movement: aggregate 0.838 → 0.890 |
| 4 | blurred | 0.958 → 0.958 (plan off → on) | **No measurable gain; link recall 0.762, intent accuracy 0.500, faithfulness 100%** |
| 4 | BoW | 0.958 → 0.962; gated 0.917 → 0.928 | Only movement: aggregate 0.838 → 0.870; below Phase 3's 0.965 because seedless A02 no longer expands (linking-failure rule) |
| 5 | live (manual, 2026-11-15) | top-6: 30/30 answerable gold hit; intent 10/36 (0.278) | **First live numbers: retrieval finds every answerable case; QU intent is the weak link.** 14/36 ran vector-only (no gazetteer seed or empty expansion), 12/36 gated off; 6/6 unanswerable still returned documents (no abstention) |

Phase 3 exit numbers (off → on): Precision@6 0.217 → 0.217,
Recall@6 1.000 → 1.000, nDCG@6 0.958 → 0.958 on both setups;
gated subset blurred 0.931 → 0.931, BoW 0.917 → 0.936. Trigger
rate 13/36 (BoW) / 11/36 (blurred) queries — see the note below
on the blurred count; mean top-6 Jaccard vs base 0.88 — variants
DO move rankings, they just do not improve them on 7 docs.
Recall@20 is 1.000 by construction on this corpus (the pool
holds all 7 docs) — never quote it as a gain.

**Phase 4 exit numbers (plan off → on):** Precision@6 0.217 →
0.217, Recall@6 1.000 → 1.000, nDCG@6 blurred 0.958 → 0.958
(gated 0.930 → 0.930), BoW 0.958 → 0.962 (gated 0.917 →
0.928). Entity-link accuracy (entity nodes only: gold nodes
minus `doc-*`): mean recall **0.762**, exact-set rate 0.611
(ceiling below 1.0 — gold nodes include answer nodes the
question never mentions). Intent accuracy vs the deliberate
§4 labels: **18/36 = 0.500** (lookup 0.500, multi-hop 0.500,
comparison 0.667, aggregate 0.500, unanswerable 0.333 — the
unanswerable confusion: only U05 is scored `unanswerable`,
and its gold label is diagnosis; intent ≠ answerability).
Rewrite faithfulness: generated preservation rate 0.857 (BoW)
 / 0.800 (blurred) — the stub's code-stripping variant being
caught — and the kept-variant re-check is 100% on both
setups. Gate opened on 14/36 (BoW) / 12/36 (blurred)
questions. **Note on the Phase 3 trigger counts:** the
blurred count is now 11/36, not 12/36 — Worker A's gazetteer
normalisation lets U04 ("building B2") link, so it is no
longer a gazetteer miss (see `git show 48093a4:docs/hybrid-retrieval-phase4.md`
§7 for the verified cause); every Phase 3 headline number
still reproduces.

**Grid search (w_graph, vec:exact 5:1, blurred):** 0.30 → 0.957,
0.40 (priors, kept) → 0.958, 0.50 → 0.978. The priors are kept
per the "keep priors if flat" rule — 0.50's whole advantage is 3
ranking swaps on 30 cases. **First to re-check live: w_graph =
0.50.**

**LTR:** every evaluated query logs every candidate's full §4.1
feature row (`ltr_feature_rows.json` in MLflow). Yield: **252
labelled pairs (210 answerable) vs ~3,000 needed for LambdaMART
— LTR training is PENDING DATA.** No training code exists.

## 9. What was deliberately NOT built, and why

- **No cross-encoder reranker** (report §4.6 `bge-reranker-v2-m3`):
  locked owner decision — the "reranker" is the deterministic
  fusion formula. The graph-prefix A/B (§4.4e) is inapplicable
  without a cross-encoder to feed the prefix into, so it is
  skipped, not deferred; run it only if a cross-encoder is ever
  adopted, with the >2-point nDCG@6 bar from §4.7.
- **No BM25 / sparse leg** (Phase 1 without BM25, locked):
  `bm25_rank` is logged as `null`, never invented. Adding it is a
  Phase 1-scope build (Qdrant sparse vectors / payload index),
  not a tuning change.
- **No HyDE, no step-back prompting:** HyDE's hallucinated
  hypothesis is the highest-drift expansion on a 3B model
  (report §2); step-back loses the specificity exact-code
  questions need. Both deferred, gated-only if ever tried.
- **No LLM-as-reranker, no GNN reranker, no Text2Cypher:**
  LLM reranking spends the scarcest resource (3B calls) on a task
  the fusion does deterministically; GNN needs MS MARCO-scale
  training; Text2Cypher lets the 3B write Cypher — the least
  reliable link and a read-safety risk. Fixed Cypher + gazetteer
  first.
- **No LTR training:** 252 pairs is 8% of the threshold; training
  on this golden set would overfit its quirks. Logging only.
- **No execution-path wiring, and no routing consumes intent:**
  the plan is built and evaluated, and Phase 5 built the live
  sources the wiring needs (`build_hybrid_retriever`,
  §6b) — but `search_documents`, the `retrieval_context` hook,
  the route node and skill selection are still untouched.
  Intent accuracy is 0.500 on the (now historical) fake setup
  (§8) — nothing
  downstream may treat the scored intent as ground truth until
  the live A/B in §11 passes. The opt-in wiring is §12
  (`execution.retrieval.query_plan`).
- **No intent-weight tuning on this golden set:** `W_VEC /
  W_GRAPH / W_EXACT` (0.50 / 0.30 / 0.20) are documented
  priors, not tuned; re-tuning them to lift 0.500 on 36 cases
  would be overfitting the fake BoW overlap.
- **No 2-hop traversal as default:** 2 hops is where explosion
  lives; 1 hop + PPR covers the multi-hop cases on this corpus
  (multi-hop nDCG@6 1.000 since Phase 2).
- **No per-variant parallel retrieval in the fake path:** the
  calls are independent and could run concurrently live; the
  fake corpus is too small for it to matter. A live optimisation.

## 10. Locked decisions (all of them, in one place)

Retrieve-then-traverse + ontology-aware reranking (NOT GraphRAG /
LightRAG / HippoRAG wholesale — the curated ontology already
exists). No reranker model; fusion priors `final = 0.50·z(vec) +
0.40·z(graph_score) + 0.10·exact` (w_graph = 0.50 is the
first-to-recheck-live runner-up, priors stay 0.40). Full
graph_score `= 0.45·z(PPR) + 0.30·z(path) + 0.25·coverage` with
Phase 1 G1/G4/G5 adjustments + G8 hub penalty inside the path
term; PPR via log → min-max (NOT z-scored), `restart_prob =
0.5`. 4 hard guardrails (§3). RELATED_TO at 0.25 with
guardrail-2 cap. Traversal 1 hop, fan-out ≤10/type, total ≤50.
Phase 1 WITHOUT BM25. Candidates = Qdrant top-40 dense ∪ Neo4j
1-hop (≤50), RRF k=60 → top-30, final top-6. Context budget
3,000 total, ~200 tokens / ≤20 triples. DOCUMENTED_BY direction
Asset → Document. Pilot mission `fault_analysis`. Multi-query
gated only (low-confidence / no-exact-match, ≤3 variants), HyDE
+ decomposition deferred except the gated decomposition in
Phase 3. Embedding model is the configured EMBEDDING_MODEL with
per-part overrides (already built — do not modify
`infra/config.py`, `runtime/llm_factory.py`, or the embedding paths
in `infra/qdrant_client.py`).

## 11. Live-verification checklist (user's machine)

**Done in Phase 5** (code, verified with fakes/mocks only —
no live numbers): the factory
(`build_hybrid_retriever`, §6b — renamed from
`build_live_hybrid_retriever` in the 2026-11-14 fake
removal), the real-source replacement in `HybridRetriever`
(counts / links / texts from Qdrant), the live adjacency for
PPR / coverage / hub, the dynamic gazetteer (live-mode keys
from the ontology), and the live eval target
(`make eval-retrieval-live`, informational verdict, fail-fast
preflight). The only live-mode behaviour verified in this VM
is the preflight failing fast with exit 2 (default env:
embedding config; dummy config: Qdrant unreachable at
`http://localhost:6333`).

**First live run (2026-11-15).** The golden set has now run
against the real stores through `scripts/manual/
verify_retrieval_live.py --golden-set` (QU + retrieval, plan
path): Qdrant `technical_documents`, 7 points,
`qwen3-embedding-0.6b` query embeddings; Neo4j reachable
(16 nodes); gazetteer 4 assets / 7 components / 2 buildings /
3 documents. Result: **30/30 answerable questions had a gold
chunk in the top-6**; **intent 10/36 = 0.278**; graph states
`ok=22`, `no_seed=14`, `no_expansion=0`; 12/36 gated off
(14 questions "no confident link", 12 "confident — no
expansion", 1 "all rewrite variants dropped by guardrails").
The 6 misses are exactly the 6 unanswerable cases
(`gold_chunk_ids: []`), and all 6 returned documents —
retrieval has no abstention. `graph_missing` was True on
14/36 while Neo4j was reachable: that flag means "no seed /
empty expansion", not "Neo4j down" (see the manual README).
These are top-6 hit numbers; nDCG / MRR / Precision live
numbers are still open — `make eval-retrieval-live` remains
the runner for the §8 metric table.

**Still open** — everything below needs the user's machine:

1. **Set `EMBEDDING_MODEL` in `.env` to the model name your
   LiteLLM proxy serves** (he sets it himself — never ask for
   its value). `EMBEDDING_API_BASE` / `EMBEDDING_API_KEY`
   default to the LLM proxy values when left empty; set
   `EMBEDDING_MODEL_INDEX` / `EMBEDDING_MODEL_QUERY` only if
   the index and query models differ (they must produce
   compatible vectors — changing the index model requires
   re-indexing Qdrant). Pull and confirm the working tree
   matches the pushed Phase 0–5 state (no local `.git` in
   this VM — push from the parent agent; do not push from
   here).
2. **Seed Qdrant:** `make seed` (re-seeds Qdrant docs with
   payload links) or call
   `infra.qdrant_client.backfill_document_links()` for an existing
   collection; confirm with a Qdrant scroll
   that all 7 points carry non-empty `node_ids`.
3. **Drain Neo4j:** run the ontology L2 queue drain so the
   live graph holds the projected entities and relationships
   — this is the graph the live adjacency and the dynamic
   gazetteer read. Confirm the drain landed (node count in
   the `make eval-retrieval-live` inventory preamble).
4. **Run the golden set live:** `make eval-retrieval-live`
   (pass `TRACKING_URI=<mlflow uri>` to log to the live
   MLflow server; confirm the `agentic-runtime-retrieval`
   experiment shows the runs). Replace every fake number in
   §8 with live ones. *(2026-11-15: the full set has run
   through the manual QU+retrieval runner — top-6 hits and
   intent above; the `make eval-retrieval-live` run that
   produces the §8 nDCG/MRR/Precision table is still open.)* Read the informational verdict as what
   it is: on a 7-doc corpus with real embeddings, a FAIL is a
   finding about the corpus / embeddings, not a code failure.
   Expect the live sibling-subset gain to be SMALLER than the
   blurred fake's (real embeddings retain some code signal).
   The per-phase eval scripts (`make
   eval-retrieval-phase1/2/3/4`) are DELETED — there is no
   per-phase live counterpart to run; the live eval above is
   the only golden-set run, and its numbers replace the
   historical fake numbers in §8 when they exist.
5. **Qdrant + Neo4j live checks:** run the real vector
   retriever through the harness, then the hybrid with the
   live factory against the live Neo4j graph; confirm live
   adjacency node degrees (a Building with degree >50 is a
   real hub — the demo's buildings have degree 4–8, so the
   hub penalty was validated on small degrees only); confirm
   PPR latency on the real candidate subgraph (≤~200 nodes by
   design — the live adjacency caps at 200, §6b); confirm the
   150 ms Neo4j timeout and the vector-only fallback on a
   forced graph error; check the trace —
   `graph_adjacency_source` should read `"live"` on queries
   with a non-empty expansion (`"expansion-only"` means the
   live build failed or timed out — check the warning log;
   if it is the common case, the 0.15 s budget or the store
   latency needs looking at, not the retriever). Check the
   dynamic gazetteer refresh summary shows the real key
   counts (`{"source": "ontology", …}`); `"unreachable"`
   with zero counts means the gazetteer linked nothing on
   the whole run — fix Neo4j / the store wiring (there is no
   demo-code fallback to re-enable anymore).
6. **Re-run the w_graph grid live with 0.50 first** (the
   first-to-recheck-live runner-up in Phases 1–2; fake grid:
   0.30 → 0.957, 0.40 → 0.958, 0.50 → 0.978 — three swaps, not a
   live prediction).
7. **Live expansion A/B:** swap the stub generators for the
   live ones (the plan path builds them lazily —
   `HybridRetriever.retrieve(question, query_plan=plan)` with
   no generator arguments), re-run the Phase 3 A/B with the same exit
   criterion (no Precision@6 loss, no Recall@6/nDCG@6
   regression, gated subset reported separately). Re-tune the
   gating thresholds live (0.35 / 0.15 are fake-BoW cosine
   values): log the top-1/margin distribution on live
   traffic, target ~10–30% of queries expanding. Spot-check
   that live paraphrases never add asset names/codes, and
   that the live decomposition splits the wordings the stub
   cannot (C02 "Both X and Y", C04/C05 "Compare X with Y").
8. **Context budget:** re-measure with the real tokenizer
   (`estimate_tokens` is chars/4, an approximation).
9. **Grow the corpus before trusting Recall@20** (saturated by
   construction at 7 docs) — and before LTR (252 pairs vs ~3,000
   needed). Do NOT train a ranker on this golden set.
10. **M08 live analogue:** a query naming an asset whose gold
    document is linked to a *different* asset's component family
    (the O22/C2 → controller-doc shape); confirm the hub penalty
    demotes the building-mediated distractor rather than the gold
    doc.
11. **Live QueryPlan A/B:** swap the stub generators for the
    live ones (`build_query_plan` with no generator arguments)
    and re-run the Phase 4 A/B with the same exit criterion
    (kept-variant re-check 100%, no nDCG@6 regression, gated
    subset reported separately). Re-tune the gating thresholds
    live (0.35 / 0.15 are fake-BoW cosine values): log the
    top-1/margin distribution on live traffic, target ~10–30%
    of queries expanding. Spot-check that live paraphrases never
    add asset names/codes/thresholds (the guardrail drop rate
    on live paraphrases is itself a finding), and that the live
    decomposition splits the wordings the stub cannot (C02
    "Both X and Y", C04/C05 "Compare X with Y").
12. **Grow the QU golden set** before trusting any QueryPlan
    claim or tuning intent weights / thresholds — 36 cases
    with 5 intent labels is enough to measure the plumbing,
    not to tune on.

## 12. Opt-in wiring follow-up (from Phase 1 §6, DONE 2026-11-14)

Add an opt-in mission-config flag, e.g.
`execution.retrieval.hybrid: true` on `fault_analysis` only,
read by the `retrieval_context` hook (SessionStart, the existing
pre-retrieval hook): when set, the hook calls
`build_hybrid_retriever()` (Phase 5, §6b — the factory
now exists and does the embedding / client / store / gazetteer
work, including the real corpus doc-counts for seed
specificity) — with `query_plan=True` over it, once the live
A/B in §11.7 passes — assembles context with
`runtime/retrieval_context.py::assemble_context`, and logs the
trace (seeds, expansion, per-candidate G1–G9, guardrail flags,
expansion kind/variants/overlap) to MLflow. When unset, the hook
behaves exactly as today. No change to
`search_documents` / the tool surface is needed; the wiring is
a call-site change, not a redesign. The Phase 4
variant of the same flag is `execution.retrieval.query_plan:
true`: build the QueryPlan first (live generators), then call
`build_hybrid_retriever().retrieve(question,
query_plan=plan)` and log the plan (intent, margin, seeds,
gating, fallback reason, kept/dropped variants with reasons)
to MLflow alongside the trace.

DONE 2026-11-14 (commit pending — not pushed yet): the wiring
landed as analyzed, with one shared call-site helper
(`runtime/retrieval_live.py::hybrid_documents`) used by both
seams. Seam A — the `retrieval_context` hook reads
`execution.retrieval.hybrid` / `query_plan` on `fault_analysis`
(`seeds/missions/fault_analysis.yaml`: `hybrid: true`,
`query_plan: false`); the documents section becomes the assembled
hybrid context (docs + triples on the plan path) with honest
provenance headers, and any hybrid failure falls back to plain
vector search. Seam B — the `knowledge_retrieval` capability node
reads the same `hybrid` flag and returns fused top-6 document
evidence instead of top-5 vector; it never builds a plan. Two
deviations from the sketch above, both deliberate: (1) the
capability node falls back to vector search when hybrid fails
instead of recording error evidence — the error-evidence contract
would have broken the mock-mode eval (`test_eval_mock_mode_logs_to_mlflow`)
and every run without live stores, since the eval/manual seams mock
`repositories`; only when both arms fail is error evidence recorded.
(2) The trace is logged with the standard logger (docs, triples,
tokens, `graph_missing`, plan intent), not to MLflow — the MLflow
trace logging from the sketch is still open. The tool
`search_technical_documents` stays vector-only (highest scope risk).
Live verification is still open: no live Qdrant/Neo4j numbers exist
in this VM; run `make eval-retrieval-live` and
`scripts/manual/verify_retrieval_live.py` on the machine with the
real stores. After pulling: `make seed` (the YAML flags reach the
DB mission row) + restart the worker.
