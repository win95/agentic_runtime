# Hybrid retrieval (vector + graph)

## Mục đích
Truy xuất tài liệu kết hợp Qdrant (vector) và Neo4j (đồ thị ontology):
liên kết tài liệu ↔ thực thể, mở rộng đồ thị, hợp nhất điểm bằng một
công thức cố định, kèm QueryPlan để quyết định khi nào mở rộng truy vấn.

## Thành phần chính (`runtime/`)
- Liên kết + hợp nhất: `retrieval_linking.py`, `retrieval_fusion.py`,
  `retrieval_weights.py`, `retrieval_hybrid.py` (`HybridRetriever`).
- Đồ thị: `retrieval_graph.py` (1-hop, coverage, hub), `retrieval_ppr.py`
  (Personalized PageRank thuần Python).
- Mở rộng truy vấn: `retrieval_expansion.py`, `retrieval_decompose.py`;
  QueryPlan: `retrieval_query_plan.py`, `retrieval_intent.py`.
- Nối live: `retrieval_live.py` (`build_hybrid_retriever`,
  `hybrid_documents`), hook `retrieval_context`.
- Đo lường: `retrieval_harness.py`, `retrieval_metrics.py` (trong
  `services/rag_mcp_server/rag/runtime/`).
- Doc as-built đầy đủ: `docs/hybrid-retrieval.md`.

## Các phase (tóm tắt từ doc phase0–5 đã xóa)
| Phase | Nội dung | Còn lại |
|---|---|---|
| 0 | Golden set (bám dữ liệu seed O21) + harness + baseline | Golden set + harness; baseline giả đã xóa |
| 1 | Gắn link payload, mở rộng Neo4j 1-hop, fusion có trọng số | Code linking / fusion / context assembly |
| 2 | PPR + coverage + hub penalty | `0.45·minmax_log(PPR) + 0.30·z(path) + 0.25·coverage` |
| 3 | Mở rộng có cổng (gated), tách câu hỏi, log feature LTR | Chỉ log, chưa train LTR (chờ dữ liệu) |
| 4 | QueryPlan: entity link + intent + một cổng duy nhất; guardrail rewrite (không HyDE) | Code QueryPlan |
| 5 | Nối nguồn thật (Qdrant + Neo4j), gazetteer động, eval live | Không đổi công thức chấm điểm |

## Chạy / test
Test retrieval nằm trong rag service (`services/rag_mcp_server/tests/`);
test platform `tests/test_retrieval_*.py` không còn.

Eval live (script live eval phía platform — `scripts/eval_retrieval_live.py`, `make eval-retrieval-live` — đã gỡ 2026-12-24: import gãy từ khi tách RAG và golden set mặc định đã xóa; logic eval còn ở `services/rag_mcp_server/rag/runtime/retrieval_harness.py`, cần golden set mới).

## Quyết định chính
- 2026-11-14 (phương án B): xóa toàn bộ fake (embedding giả, Qdrant giả,
  script eval từng phase); mọi con số đo trên fake là LỊCH SỬ, không tái
  lập được. Eval live từng là `make eval-retrieval-live` — đã gỡ 2026-12-24 (xem trên).
- PPR dùng log rồi min-max (không z-score); phương án "doc thừa hưởng
  PPR của entity lân cận" bị loại (nDCG@6 giảm).
- Neo4j lỗi → chạy vector-only; hybrid lỗi → fallback vector.
- Mission pilot `fault_analysis` đã archive (2026-11-27); tool
  `search_documents` vẫn vector-only theo thiết kế.
