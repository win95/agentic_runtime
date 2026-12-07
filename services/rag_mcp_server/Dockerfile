FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY services/rag_mcp_server/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY services ./services
COPY runtime ./runtime

EXPOSE 8002

CMD ["uvicorn", "services.rag_mcp_server.main:app", "--host", "0.0.0.0", "--port", "8002"]