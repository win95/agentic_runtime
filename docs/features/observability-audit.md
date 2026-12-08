# Audit & observability (MLflow)

## Mục đích
Ghi lại mọi run để làm căn cứ: trace MLflow (span node / LLM / tool,
token), bảng audit tool call, usage LLM; và các pipeline đánh giá
agent / model.

## Thành phần chính
- **Tracing:** `infra/mlflow_setup.py` — `mlflow.langchain.autolog()`;
  không bao giờ crash / treo process; nếu MLflow lỗi thì thử lại sau
  một khoảng cooldown (không tắt vĩnh viễn). Service `mlflow` ở `:5000`
  (`docker/mlflow/Dockerfile`). LangSmith vẫn tách riêng
  (`infra/langsmith_setup.py`).
- **Bảng DB:** `executions`, `execution_results`, `audit_logs` (1 dòng /
  tool call agent thấy, có `resolved_args`, `upstream_tool`),
  `llm_usage`, `long_term_memories` (`app/models.py`).
- **Agent check theo yêu cầu:** `scripts/manual/agent_check.py`
  (`make agent-check`) — chạy mission thật với LLM thật, ghi experiment
  `agent-check`; chỉ chạy khi được yêu cầu (không cron / CI). Chi tiết:
  `docs/agent-check-pipeline.md`.
- **Báo cáo MLflow:** `scripts/manual/mlflow_report.py`
  (`make mlflow-report`), đầu ra dưới `reports/` (git-ignored).
- **Eval:** `scripts/eval_mission.py` (`make eval`, `eval-real`,
  `eval-genai`, `eval-adversarial`) — experiment
  `agentic-runtime-eval`; `scripts/eval_retrieval_live.py`
  (`make eval-retrieval-live`); `training/` (`make eval-tool-use`,
  `eval-retrieval`).

## Chạy / test
```bash
.venv/bin/python -m pytest -q tests/test_mlflow_observability.py \
  tests/test_observability_resilience.py tests/test_tracing.py \
  tests/test_migration_0017_audit.py
make agent-check
```
Kiểm chứng live: đọc trace qua MLflow (UI hoặc REST API
`http://localhost:5000`), không chỉ dựa vào log.

## Quyết định chính
- MLflow là nguồn sự thật cho trace / eval / prompt.
- Bằng chứng kiểm chứng = trace MLflow.
- Lưu ý: `scripts/eval_mission.py` hiện nhắm mặc định mission
  `agent_lark_me_mission` (`DEFAULT_MISSION`); mission `fault_analysis`
  đã archive (PR #20) nên không còn là mục tiêu eval — xem phần rà soát
  pipeline MLflow riêng.
