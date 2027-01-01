FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY services/file_link_mcp/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY services/file_link_mcp ./services/file_link_mcp
COPY services/__init__.py ./services/__init__.py

EXPOSE 8005

CMD ["uvicorn", "services.file_link_mcp.main:app", "--host", "0.0.0.0", "--port", "8005"]
