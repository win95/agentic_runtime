.PHONY: install install-requirements run-api run-worker run-beat migrate migrate-users run-user-service run-admin-ui seed-admin test lint docker-up docker-down seed seed-dry-run new-agent seed-agent ingest ingest-dry-run demo eval eval-adversarial eval-real eval-record eval-genai eval-genai-real langgraph-dev gen-synthetic-data eval-tool-use eval-retrieval train-embedding train-llm mlflow-report agent-check eval-retrieval-live

# Prefer the project venv when it exists (this checkout), else system python.
# Absolute when the venv exists: migrate-users cds into
# services/user_service first, so a relative .venv/bin/python would
# resolve there and fail with Error 127.
PYTHON := $(shell [ -x .venv/bin/python ] && echo $(CURDIR)/.venv/bin/python || echo python)

install:
	pip install -e ".[dev]"

# Pinned snapshot for reproducible local installs (see requirements.txt).
install-requirements:
	pip install -r requirements.txt

run-api:
	scripts/run-service.sh api uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# User service (independent service, same repo) — port 8001.
run-user-service:
	scripts/run-service.sh user-service uvicorn services.user_service.main:app --host 0.0.0.0 --port 8001 --reload

# Admin UI (kỳ 1: read-only monitor) — port 8004, loopback-only (no login
# of its own in kỳ 1). Serves services/admin_ui/static at / and the
# read-only API at /api/*. Reads .env + .env.admin-ui via run-service.sh.
run-admin-ui:
	scripts/run-service.sh admin-ui uvicorn services.admin_ui.main:app --host 127.0.0.1 --port 8004 --reload

run-worker:
	scripts/run-service.sh worker celery -A app.worker.celery_app worker --loglevel=info

# Celery beat — fires run_due_schedules every 60s. Schedules never fire
# without it: `make run-worker` alone only executes, it does not tick.
# Local runs need both processes (two terminals); in Docker the `beat`
# service in docker-compose.yml covers it.
run-beat:
	scripts/run-service.sh beat celery -A app.worker.celery_app beat --loglevel=info

# Apply Alembic migrations (alembic/versions). Fresh DB: upgrade head.
# A DB created by init_db()/create_all before migrations existed gets
# `alembic stamp head` once instead — see alembic/env.py.
migrate:
	scripts/run-service.sh api $(PYTHON) -m alembic upgrade head

# User-service migrations (own chain, own DB — see
# services/user_service/README.md). Run from services/user_service.
migrate-users:
	cd services/user_service && $(CURDIR)/scripts/run-service.sh user-service $(PYTHON) -m alembic upgrade head

# One-off admin seed for the user service. Needs ADMIN_EMAIL and
# ADMIN_PASSWORD in the environment. Idempotent.
seed-admin:
	scripts/run-service.sh user-service $(PYTHON) -m services.user_service.seed_admin

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check app runtime infra tests seeds scripts alembic services

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

# Seed demo data (asset O21, October 2026): missions + agents +
# schedules + Postgres rows + Qdrant docs + Neo4j relations (via L1 + drain).
# Idempotent — re-running changes nothing. Needs the stores up
# (docker compose up -d) and the LiteLLM proxy for Qdrant embeddings.
seed:
	scripts/run-service.sh seed $(PYTHON) -m seeds.seed_demo_data

# Scaffold a new agent + mission + skill (see docs/agents-harness.md).
new-agent:
	@test -n "$(NAME)" || (echo "Usage: make new-agent NAME=my_agent" && exit 1)
	$(PYTHON) -m scripts.new_agent "$(NAME)"

# Seed only the agent/mission YAMLs for one scaffolded agent.
seed-agent:
	@test -n "$(AGENT)" || (echo "Usage: make seed-agent AGENT=... MISSION=..." && exit 1)
	@test -n "$(MISSION)" || (echo "Usage: make seed-agent AGENT=... MISSION=..." && exit 1)
	scripts/run-service.sh seed $(PYTHON) -m seeds.load_missions --agent "$(AGENT)" --mission "$(MISSION)"

# Validate the seed data without touching any store.
seed-dry-run:
	scripts/run-service.sh seed $(PYTHON) -m seeds.seed_demo_data --dry-run

# Batch ingest (Option B): process JSON files in the rag-service inbox
# (services/rag_mcp_server/rag/ingest/inbox). PR #21 moved ingest/ and
# ontology/ under services/rag_mcp_server/ — the runner is now
# services.rag_mcp_server.rag.ingest.run, NOT `ingest.run` (deleted).
# See docs/ingest.md. Retries pending quarantined rows:
#   $(PYTHON) -m services.rag_mcp_server.rag.ingest.run --retry
# No run-service.sh wrapper: there is no .env.<service> file for the
# rag service, and the runner reads .env itself via its own settings.
ingest:
	$(PYTHON) -m services.rag_mcp_server.rag.ingest.run

# Validate ingest files without writing to any store.
ingest-dry-run:
	$(PYTHON) -m services.rag_mcp_server.rag.ingest.run --dry-run

# End-to-end smoke test against a running API (needs the 4 LiteLLM vars).
demo:
	$(PYTHON) scripts/smoke_e2e.py

# Mission eval (scripts/eval_mission.py) on the eval set
# scripts/eval_sets/<MISSION>.json — Lark tools are fixtures, never the
# real API. Optional: MISSION=<id> GOLDEN_SET=<file> CASES="a b"
# TRACKING_URI=<mlflow uri>.
EVAL_ARGS = $(if $(MISSION),--mission $(MISSION)) $(if $(GOLDEN_SET),--golden-set $(GOLDEN_SET)) $(foreach c,$(CASES),--case $(c)) $(if $(TRACKING_URI),--tracking-uri $(TRACKING_URI))

# Replay the recorded LLM tapes (no key/proxy needed), log to MLflow.
eval:
	$(PYTHON) scripts/eval_mission.py --mock-llm $(EVAL_ARGS)

# Prompt-injection checks (replay, no MLflow).
eval-adversarial:
	$(PYTHON) scripts/eval_mission.py --mock-llm --adversarial $(EVAL_ARGS)

# Same cases with the real configured LLM (LLM_PROVIDER/LLM_MODEL).
eval-real:
	$(PYTHON) scripts/eval_mission.py --real $(EVAL_ARGS)

# Real LLM + (re)write the tapes that `make eval` replays. Re-record
# after a mission/skill/prompt change (replay then reports a mismatch).
eval-record:
	$(PYTHON) scripts/eval_mission.py --real --record $(EVAL_ARGS)

# GenAI eval: classic eval + mlflow.genai.evaluate with an LLM judge
# (one judge call per case — use CASES="..." for a subset).
# Predictions are replayed unless eval-genai-real.
eval-genai:
	$(PYTHON) scripts/eval_mission.py --mock-llm --genai $(EVAL_ARGS)

eval-genai-real:
	$(PYTHON) scripts/eval_mission.py --real --genai $(EVAL_ARGS)

# On-demand live-agent check (real LLM, MLflow experiment `agent-check`).
# Runs ONLY when invoked — no cron, hook, CI or other target calls it.
#   make agent-check [MISSIONS=system_admin] [TRACKING_URI=sqlite:////tmp/mlruns-agent-check/mlflow.db]
# See docs/agent-check-pipeline.md.
# Host-run check: the MCP server is reached through its published port
# (docker-compose mcp-tools: 3003:3000), not the in-network address that
# worker-lark uses. An explicit LARK_MCP_SERVER_URL in .env still wins.
AGENT_CHECK_LARK_MCP_URL ?= http://localhost:3003/mcp
agent-check:
	$(PYTHON) scripts/manual/agent_check.py --mcp-url lark=$(AGENT_CHECK_LARK_MCP_URL) $(if $(MISSIONS),--missions $(MISSIONS)) $(if $(TRACKING_URI),--tracking-uri $(TRACKING_URI))

# Rebuild the MLflow trace report for one agent's sessions (read-only;
# needs the MLflow server only). AGENT=<id> picks one agent (unset =
# all agents); SESSION_PREFIX=<prefix> overrides the default prefix lark-.
# Outputs under reports/ (git-ignored).
mlflow-report:
	$(PYTHON) scripts/manual/mlflow_report.py $(if $(AGENT),--agent $(AGENT)) $(if $(SESSION_PREFIX),--session-prefix $(SESSION_PREFIX))

# LangGraph dev server (Studio + traces) — http://localhost:8123
langgraph-dev:
	langgraph dev --allow-blocking

# --- Fine-tuning lifecycle (docs/fine-tuning-lifecycle.md) ---
# Synthetic data only — no real data yet. Train targets need torch/GPU
# (pip install -r training/requirements-training.txt on the training
# machine) and a real base model in training/configs/*.yaml; without
# them they stop with a clear message.

gen-synthetic-data:
	$(PYTHON) -m training.common.synthetic --out-dir training/data

# The synthetic data is generated on demand (training/data/ is ignored).
training/data/synthetic_tool_use.jsonl training/data/synthetic_embedding.jsonl:
	$(MAKE) gen-synthetic-data

eval-tool-use: training/data/synthetic_tool_use.jsonl
	$(PYTHON) -m training.llm.eval_tool_use --data training/data/synthetic_tool_use.jsonl --mock-predictions --no-mlflow

eval-retrieval: training/data/synthetic_embedding.jsonl
	@test -n "$(MODEL)" || (echo "Usage: make eval-retrieval MODEL=<model> [BASELINE=<model>]" && exit 2)
	$(PYTHON) -m training.embedding.eval_retrieval --data training/data/synthetic_embedding.jsonl --model $(MODEL) $(if $(BASELINE),--baseline-model $(BASELINE)) --no-mlflow

# Phase 5 live retrieval eval: the golden set against the REAL stores
# (real Qdrant + real Neo4j + real LiteLLM query embeddings). Fails
# fast with exit code 2 when the embedding config or Qdrant is
# missing; Neo4j down degrades to a vector-only live run (guardrail
# 3). The PASS/FAIL verdict uses the Phase 1 exit criterion but is
# INFORMATIONAL live — exit code is 0 once the eval completes, even
# on a FAIL. No grid search (live grid re-runs are the user's call).
# Pass TRACKING_URI=<mlflow uri> to log to MLflow, GOLDEN_SET=<file>
# for another golden set.
eval-retrieval-live:
	$(PYTHON) -m scripts.eval_retrieval_live $(if $(TRACKING_URI),--tracking-uri $(TRACKING_URI)) $(if $(GOLDEN_SET),--golden-set $(GOLDEN_SET))

train-embedding:
	$(PYTHON) -m training.embedding.train --config training/configs/embedding.yaml

train-llm:
	$(PYTHON) -m training.llm.train_sft --config training/configs/llm_sft.yaml

