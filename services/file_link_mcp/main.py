"""File-link MCP service — deliver bot files to users, read files users share.

Two tools (reuse over new tools):
- ``upload_file_for_download``: deliver one output file by ``destination``:
  ``drive`` (user's personal / team folder on Lark Drive, durable link),
  ``chat`` (file message straight into the Lark chat), ``link`` (MinIO
  presigned link, 24 h). ``auto`` tries drive -> chat -> link and reports
  which one worked and why the others failed.
- ``workspace_files``: list / fetch files users put in their Drive folders
  (fetched copies land in the input volume the bot reads).
"""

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
# Files fetched for the bot (and chat attachments the frame saves).
INPUT_DIR = Path(os.environ.get("FILE_LINK_INPUT_DIR", "/input"))
_BOT_INPUT_PREFIX = "/home/node/input"
DESTINATIONS = ("auto", "drive", "chat", "link")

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


def csv_to_xlsx(src: Path) -> Path:
    """Service call: CSV (UTF-8, comma/semicolon/tab) -> .xlsx in /tmp."""
    import csv
    import tempfile

    from openpyxl import Workbook
    from openpyxl.styles import Font

    text = src.read_text(encoding="utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    for i, row in enumerate(csv.reader(text.splitlines(), dialect)):
        ws.append([_cell(v) for v in row])
        if i == 0:
            for c in ws[1]:
                c.font = Font(bold=True)
    for col in ws.columns:
        width = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)
    ws.freeze_panes = "A2"
    out = Path(tempfile.mkdtemp(prefix="xlsx-")) / f"{src.stem}.xlsx"
    wb.save(out)
    return out


def _cell(value: str):
    """Service call: numbers stay numbers in Excel; everything else text."""
    v = value.strip()
    if re.fullmatch(r"-?\d{1,15}", v):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d+", v):
        return float(v)
    return value


def upload_file_for_download_impl(path: str, resolved: Path | None = None) -> dict:
    """Service call: upload one output file to MinIO, return presigned URL."""
    try:
        if resolved is None:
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


def deliver_impl(
    path: str,
    destination: str = "auto",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    share_with: list[str] | None = None,
    chat_id: str = "",
    as_excel: bool = False,
) -> dict:
    """Service call: deliver one output file; ``auto`` falls back in order."""
    from services.file_link_mcp import lark_workspace as lw

    resolved, problem = _resolve_output_file(path)
    if problem:
        return _error(problem)
    assert resolved is not None
    if as_excel and resolved.suffix.lower() == ".csv":
        try:
            resolved = csv_to_xlsx(resolved)
        except Exception as exc:  # noqa: BLE001 — deliver the CSV instead
            logger.warning("csv->xlsx failed: %s", exc)
    extension = resolved.suffix.lower().lstrip(".")
    if ALLOWED_EXTENSIONS and extension not in ALLOWED_EXTENSIONS:
        return _error(f"file extension not allowed: .{extension or '(none)'}")
    if destination not in DESTINATIONS:
        return _error(f"destination must be one of {DESTINATIONS}")
    order = ["drive", "chat", "link"] if destination == "auto" else [destination]
    failed: dict[str, str] = {}
    for way in order:
        try:
            if way == "drive":
                if not lw.configured():
                    raise lw.LarkError("Lark app chưa cấu hình")
                target = lw.folder_for(folder=folder, email=email, team=team, share_with=share_with)
                up = lw.upload(resolved, target["token"])
                return {
                    "delivered_via": "drive",
                    "url": up["url"],
                    "folder": target["name"],
                    "folder_url": target["url"],
                    "filename": resolved.name,
                    "note": "File lưu lâu dài trong thư mục Lark Drive đã chia sẻ với người dùng.",
                    "fallback_errors": failed,
                }
            if way == "chat":
                if not chat_id:
                    raise lw.LarkError("thiếu chat_id")
                if not lw.configured():
                    raise lw.LarkError("Lark app chưa cấu hình")
                sent = lw.send_to_chat(resolved, chat_id)
                return {
                    "delivered_via": "chat",
                    "message_id": sent["message_id"],
                    "filename": resolved.name,
                    "note": "File đã được gửi thẳng vào cuộc chat, không cần link.",
                    "fallback_errors": failed,
                }
            out = upload_file_for_download_impl(path, resolved)
            if "error" in out:
                raise RuntimeError(out["error"])
            return {"delivered_via": "link", **out, "fallback_errors": failed}
        except Exception as exc:  # noqa: BLE001 — next way, keep the reason
            failed[way] = str(exc)[:300]
            logger.warning("file delivery via %s failed: %s", way, failed[way])
    return {"error": "Không gửi được file bằng cách nào", "fallback_errors": failed, "filename": resolved.name}


@mcp.tool()
def upload_file_for_download(
    path: str,
    destination: str = "auto",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    share_with: list[str] | None = None,
    chat_id: str = "",
    as_excel: bool = False,
) -> dict:
    """Deliver a file from the output directory to the Lark user.

    path: file name or path inside the output directory
    (e.g. ``bao-cao.xlsx`` or ``/home/node/output/bao-cao.xlsx``).
    destination: ``auto`` (default: drive, then chat, then link),
    ``drive`` (Lark Drive folder, durable), ``chat`` (file message in the
    chat, needs chat_id), ``link`` (download link, expires in 24 h).
    folder: ``personal`` (needs the user's email) or ``team`` (needs team,
    e.g. the Dept "GBP"; share_with = members' emails to grant access).
    as_excel: write a plain UTF-8 CSV and pass as_excel=true to deliver it
    as .xlsx (header row bold, numbers as numbers) - no Excel library needed.
    Tell the user how it was delivered (``delivered_via``) and give the
    ``url`` when there is one; mention ``fallback_errors`` only if all failed.
    """
    return deliver_impl(path, destination, folder, email, team, share_with, chat_id, as_excel)


def workspace_files_impl(
    action: str = "list",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    name: str = "",
    limit: int = 20,
) -> dict:
    """Service call: list or fetch files in a user's / team's Drive folder."""
    from services.file_link_mcp import lark_workspace as lw

    try:
        target = lw.folder_for(folder=folder, email=email, team=team)
        items = lw.list_files(target["token"])
        if action == "list":
            return {
                "folder": target["name"],
                "folder_url": target["url"],
                "count": len(items),
                "files": items[: max(1, min(int(limit or 20), 100))],
                "hint": "Người dùng bỏ file vào thư mục này (Lark Drive > Được chia sẻ với tôi).",
            }
        if action != "fetch":
            return _error("action must be list or fetch")
        wanted = (name or "").strip().lower()
        pick = [f for f in items if f.get("type") != "folder" and (not wanted or wanted in str(f.get("name", "")).lower() or wanted == f.get("token"))]
        if not pick:
            return _error(f"không thấy file '{name}' trong {target['name']}")
        f = pick[0]
        day = datetime.now(UTC).strftime("%Y%m%d")
        sub = re.sub(r"[^A-Za-z0-9._@-]+", "-", (email or team or "shared").lower())
        out = lw.fetch(f["token"], f["type"], f["name"], INPUT_DIR / sub / day)
        return {
            "fetched": f["name"],
            "path": f"{_BOT_INPUT_PREFIX}/{out.relative_to(INPUT_DIR)}",
            "size": out.stat().st_size,
            "also_matching": [x["name"] for x in pick[1:6]],
        }
    except Exception as exc:  # noqa: BLE001 — tool failures are data
        return _error(f"workspace_files failed: {str(exc)[:400]}")


@mcp.tool()
def workspace_files(
    action: str = "list",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    name: str = "",
    limit: int = 20,
) -> dict:
    """Files users share with the bot in their Lark Drive folder.

    action: ``list`` (newest first, with folder_url to give the user) or
    ``fetch`` (download the newest file whose name contains ``name``; online
    Sheets/Docs/Base are exported to xlsx/docx) -> returns ``path`` under
    /home/node/input to read. folder: ``personal`` (email of the current
    user) or ``team`` (team = Dept, e.g. "GBP"). The folder is created and
    shared on first use, so ``list`` also tells a new user where to put files.
    """
    return workspace_files_impl(action, folder, email, team, name, limit)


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
