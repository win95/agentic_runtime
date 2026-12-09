# Admin UI image — standalone FastAPI app, port 8004 (internal-only).
# Build context is the repo root (see docker-compose.dev.yml — the service
# lives in the dev compose, not the main compose).
# The service reads (never writes): Postgres, Redis, the platform API,
# mission YAMLs, .env/.env.example, runtime/*.py constants, log files.
# It imports NO app.* code — its DB tables are declared locally in
# services/admin_ui/store.py — but it does import
# runtime/context_budget.py + runtime/tool_call_enforcement.py for the
# /api/limits table, so runtime/ is copied in.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY services/admin_ui/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY services/admin_ui ./services/admin_ui
COPY runtime ./runtime
COPY seeds ./seeds
COPY .env.example ./.env.example

EXPOSE 8004

CMD ["uvicorn", "services.admin_ui.main:app", "--host", "0.0.0.0", "--port", "8004"]
