# Lark frame image — the WS/webhook bridge between Lark and the platform
# (services/lark_frame). Build context is the repo root; run it from
# docker-compose.dev.yml, not from the main compose (the platform stays
# on the host in the dev flow).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY services/lark_frame/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

# The frame's only runtime import: the generic NAME / NAME_FILE secret
# reader (runtime/__init__.py is a bare docstring, no heavy deps).
COPY runtime/__init__.py ./runtime/__init__.py
COPY runtime/env_secrets.py ./runtime/env_secrets.py
COPY runtime/router_budget.py ./runtime/router_budget.py
# Card-action gate (mission runtime F6/F11): stdlib-only modules the
# frame imports lazily. runtime/router/ has no __init__.py here on
# purpose (the real one pulls in the LangGraph router) — Python treats
# it as a namespace package.
COPY runtime/mission_runtime.py ./runtime/mission_runtime.py
COPY runtime/router/mission_binding.py ./runtime/router/mission_binding.py
COPY services/__init__.py ./services/__init__.py
COPY services/lark_frame ./services/lark_frame
# crm-notifier runs from this image too (command override in compose).
COPY services/crm_notifier ./services/crm_notifier

EXPOSE 8003

CMD ["python", "-m", "services.lark_frame"]
