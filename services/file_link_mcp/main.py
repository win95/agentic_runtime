"""File-link MCP service — upload bot output files, return download links."""

from __future__ import annotations

import io
import logging
import mimetypes
import os
import re
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.routing import Route

logger = logging.getLogger(__name__)

# Service call: env config, reusing the platform MINIO_* names.
OUTPUT_DIR = Path(os.environ.get("FILE_LINK_OUTPUT_DIR", "/output"))
MAX_BYTES = int(os.environ.get("FILE_LINK_MAX_BYTES", str(10 * 1024 * 1024)))
TOKEN = os.environ.get("FILE_LINK_MCP_TOKEN", "")
PRESIGN_TTL = int(os.environ.get("MINIO_ARTIFACTS_PRESIGN_TTL_SECONDS", "86400"))
_DEFAULT_EXTENSIONS = (
    "csv,xlsx,xls,pdf,txt,md,json,xml,html,log,docx,pptx,png,jpg,jpeg,gif,zip"
)
_extensions_env = os.environ.get("FILE_LINK_ALLOWED_EXTENSIONS", "").strip()
ALLOWED_EXTENSIONS = (
    frozenset()
    if _extensions_env == "*"
    else frozenset(
        e.strip().lower().lstrip(".")
        for e in (_extensions_env or _DEFAULT_EXTENSIONS).split(",")
        if e.strip()
    )
)
# Bot-side mount path for the same volume; accepted as a path prefix.
_BOT_OUTPUT_PREFIX = "/home/node/output"

mcp = FastMCP("file-link-mcp")


def _error(message: str) -> dict:
    """Service call: uniform tool error payload, never raises."""
    return {"error": message}


def _resolve_output_file(path: str) -> tuple[Path | None, str | None]:
    """Service call: resolve path inside the output volume or explain refusal."""
    raw = str(path or "").strip()
    if not raw:
        return None, "path must not be empty"
    if raw == _BOT_OUTPUT_PREFIX or raw.startswith(_BOT_OUTPUT_PREFIX + "/"):
        raw = raw[len(_BOT_OUTPUT_PREFIX):].lstrip("/")
    root = OUTPUT_DIR.resolve()
    candidate = Path(raw)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        return None, f"path escapes the output directory: {path!r}"
    if not resolved.is_file():
        return None, f"file not found in output directory: {path!r}"
    return resolved, None


def _minio_client(endpoint: str, secure: bool):
    """Service call: MinIO client with bounded timeouts, or None unconfigured."""
    access = os.environ.get("MINIO_ACCESS_KEY", "")
    secret = os.environ.get("MINIO_SECRET_KEY", "")
    if not access or not secret or not endpoint:
        return None
    import urllib3
    from minio import Minio

    http = urllib3.PoolManager(
        timeout=urllib3.Timeout(connect=3.0, read=15.0), retries=False
    )
    return Minio(
        endpoint,
        access_key=access,
        secret_key=secret,
        secure=secure,
        region=os.environ.get("MINIO_REGION", "us-east-1"),
        http_client=http,
    )


def _truthy(value: str) -> bool:
    """Service call: parse a boolean env value."""
    return value.strip().lower() in {"1", "true", "yes", "on"}


def upload_file_for_download_impl(path: str) -> dict:
    """Service call: upload one output file to MinIO, return presigned URL."""
    try:
        resolved, problem = _resolve_output_file(path)
        if problem:
            return _error(problem)
        assert resolved is not None
        extension = resolved.suffix.lower().lstrip(".")
        if ALLOWED_EXTENSIONS and extension not in ALLOWED_EXTENSIONS:
            return _error(f"file extension not allowed: .{extension or '(none)'}")
        data = resolved.read_bytes()
        if not data:
            return _error(f"file is empty: {resolved.name}")
        if len(data) > MAX_BYTES:
            return _error(
                f"file is {len(data)} bytes, over the {MAX_BYTES} byte cap"
            )
        bucket = os.environ.get("MINIO_BUCKET", "agentic-runtime")
        client = _minio_client(
            os.environ.get("MINIO_ENDPOINT", ""),
            _truthy(os.environ.get("MINIO_SECURE", "false")),
        )
        if client is None:
            return _error("MinIO not configured (MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY)")
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "file"
        day = datetime.now(UTC).strftime("%Y%m%d")
        key = f"file-link/{day}/{uuid.uuid4().hex[:8]}-{safe_name}"
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        client.put_object(
            bucket,
            key,
            io.BytesIO(data),
            len(data),
            content_type=mimetypes.guess_type(resolved.name)[0]
            or "application/octet-stream",
        )
        presign = _minio_client(
            os.environ.get("MINIO_PRESIGN_ENDPOINT")
            or os.environ.get("MINIO_ENDPOINT", ""),
            _truthy(
                os.environ.get("MINIO_PRESIGN_SECURE")
                or os.environ.get("MINIO_SECURE", "false")
            ),
        )
        if presign is None:
            return _error("MinIO presign endpoint not configured")
        url = presign.presigned_get_object(
            bucket, key, expires=timedelta(seconds=PRESIGN_TTL)
        )
        return {
            "url": url,
            "filename": resolved.name,
            "size": len(data),
            "expires_in_seconds": PRESIGN_TTL,
        }
    except Exception as exc:  # noqa: BLE001 — tool failures are data, not crashes
        return _error(f"upload failed: {str(exc)[:500]}")


@mcp.tool()
def upload_file_for_download(path: str) -> dict:
    """Upload a file from the shared output directory; returns a download link.

    path: file name or path inside the output directory
    (e.g. ``bao-cao.csv`` or ``/home/node/output/bao-cao.csv``).
    Put the returned ``url`` in the reply so the Lark user can download it;
    the link expires after ``expires_in_seconds``.
    """
    return upload_file_for_download_impl(path)


def _auth_error(scope) -> str | None:
    """Service call: None when the request may use MCP, else 401 detail."""
    if not TOKEN:
        return "FILE_LINK_MCP_TOKEN is not configured"
    headers = {
        k.decode("latin-1").lower(): v.decode("latin-1")
        for k, v in scope.get("headers") or []
    }
    supplied = headers.get("x-api-key", "")
    if not supplied:
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, TOKEN):
        return "Invalid or missing API key"
    return None


class _McpEndpoint:
    """Service call: token gate, then the streamable-HTTP session manager."""

    def __init__(self) -> None:
        self.manager: StreamableHTTPSessionManager | None = None

    def new_manager(self) -> StreamableHTTPSessionManager:
        """Service call: fresh session manager per app start."""
        self.manager = StreamableHTTPSessionManager(
            app=mcp._mcp_server,
            json_response=mcp.settings.json_response,
            stateless=mcp.settings.stateless_http,
            security_settings=TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            ),
        )
        return self.manager

    async def __call__(self, scope, receive, send) -> None:
        """Service call: refuse unauthenticated MCP requests, else dispatch."""
        if scope["type"] == "http":
            detail = _auth_error(scope)
            if detail is not None:
                await JSONResponse({"detail": detail}, status_code=401)(
                    scope, receive, send
                )
                return
        if self.manager is None:
            await JSONResponse({"detail": "MCP not started"}, status_code=503)(
                scope, receive, send
            )
            return
        await self.manager.handle_request(scope, receive, send)


def create_app() -> FastAPI:
    """Service call: FastAPI app with /health and the MCP endpoint at /mcp."""
    endpoint = _McpEndpoint()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        """Service call: run the MCP session manager for the app lifetime."""
        async with endpoint.new_manager().run():
            yield
        endpoint.manager = None

    app = FastAPI(title="file-link-mcp", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        """Service call: static liveness for compose healthcheck."""
        return {"status": "ok"}

    app.router.routes.append(Route("/mcp", endpoint=endpoint))
    return app


app = create_app()
