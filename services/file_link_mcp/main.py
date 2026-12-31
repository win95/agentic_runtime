"""File-link MCP service — deliver bot files to users, read files users share.

Two tools (reuse over new tools):
- ``upload_file_for_download``: deliver one output file by ``destination``:
  ``drive`` (user's personal / team folder on Lark Drive, durable link),
  ``chat`` (file message straight into the Lark chat), ``link`` (MinIO
  presigned link, 24 h). ``auto`` tries drive -> chat -> link and reports
  which one worked and why the others failed.
  ``as_doc`` turns a Markdown file into a Lark Doc both sides can edit.
- ``workspace_files``: list / fetch files users put in their Drive folders
  (fetched copies land in the input volume the bot reads); read / update /
  share the Lark Docs in those folders (``lark_docs``).

A bot with its own file system passes ``path``; one without (the agent
runtime's POST /chat) passes ``content`` and reads files with ``as_text``.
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

from services.file_link_mcp import requester_token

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
# How lark-frame names a sender's folder (services/lark_frame/webhook.py).
_FRAME_UNSAFE = re.compile(r"[^\w.@-]+", re.UNICODE)
DESTINATIONS = ("auto", "drive", "chat", "link")
# File types a bot may send as text (``content``).
CONTENT_EXTENSIONS = frozenset({".csv", ".md", ".txt", ".html", ".json", ".xml"})

mcp = FastMCP("file-link-mcp")


def _error(message: str) -> dict:
    """Service call: uniform tool error payload, never raises."""
    return {"error": message}


def _resolve_output_file(path: str, content: str = "") -> tuple[Path | None, str | None]:
    """Service call: resolve path inside the output volume or explain refusal.

    With ``content`` the file is written here instead, named after ``path``."""
    raw = str(path or "").strip()
    if not raw:
        return None, "path must not be empty"
    if content:
        return _write_content(raw, content)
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


def _write_content(name: str, content: str) -> tuple[Path | None, str | None]:
    """Service call: text a bot sent -> a temp file with that name."""
    import tempfile

    safe = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", "-", name.rsplit("/", 1)[-1]).strip(". ")[:120]
    if not safe:
        return None, f"bad file name: {name!r}"
    if Path(safe).suffix.lower() not in CONTENT_EXTENSIONS:
        return None, f"content is text: use one of {', '.join(sorted(CONTENT_EXTENSIONS))} (Excel = .csv with as_excel=true)"
    data = content.encode("utf-8")
    if len(data) > MAX_BYTES:
        return None, f"content is {len(data)} bytes, over the {MAX_BYTES} byte cap"
    out = Path(tempfile.mkdtemp(prefix="content-")) / safe
    out.write_bytes(data)
    return out, None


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
    as_doc: bool = False,
    confirm: bool = False,
    content: str = "",
) -> dict:
    """Service call: deliver one output file; ``auto`` falls back in order."""
    from services.file_link_mcp import lark_workspace as lw

    if folder == "team" and (as_doc or destination in ("auto", "drive")):
        answer = _team_check(email, team, share_with, confirm)
        if answer:
            return answer
    if as_doc:
        return create_doc_impl(path, folder, email, team, share_with, content)

    resolved, problem = _resolve_output_file(path, content)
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
                target = lw.folder_for(folder=folder, email=email, team=team)
                up = lw.upload(resolved, target["token"], email, share_with if folder == "team" else None)
                return {
                    "delivered_via": "drive",
                    "url": up["url"],
                    "share_failed": up["share_failed"],
                    "folder": target["name"],
                    "filename": resolved.name,
                    "note": "File lưu lâu dài trên Lark Drive. Chỉ người được gửi mở được; chuyển link cho người khác thì họ không mở được.",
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


def _read_markdown(path: str, content: str = "") -> tuple[Path | None, str]:
    """Service call: (file, text) of a Markdown file in the output volume."""
    from services.file_link_mcp import lark_docs

    resolved, problem = _resolve_output_file(path, content)
    if problem or resolved is None:
        return None, problem or "file not found"
    if resolved.suffix.lower() not in (".md", ".txt"):
        return None, "Lark Docs cần file Markdown (.md)"
    if resolved.stat().st_size > lark_docs.MAX_MD_BYTES:
        return None, "file Markdown quá lớn (tối đa 1 MB)"
    text = resolved.read_text(encoding="utf-8-sig")
    return (resolved, text) if text.strip() else (None, "file is empty")


def _team_check(email: str, team: str, share_with: list[str] | None, confirm: bool) -> dict | None:
    """Service call: only the team's own people send to it, after a yes."""
    from services.file_link_mcp import crm_people

    try:
        if not crm_people.in_dept(email, team):
            return _error(f"người hỏi không thuộc phòng {team or '(trống)'} trong bảng Staff nên không gửi báo cáo cho phòng này được")
        if confirm:
            return None
        people = _emails([email, *(share_with or [])])
        outside = [e for e in people if not crm_people.in_dept(e, team)]
    except Exception as exc:  # noqa: BLE001 — cannot check = do not share
        return _error(str(exc)[:300])
    return {
        "needs_confirm": True,
        "will_share_with": people,
        "outside_team": outside,
        "note": "CHƯA tạo gì. Những người này (và chỉ họ) sẽ mở và sửa được file, thấy mọi số liệu trong đó, không theo quyền trên Base. Nêu rõ người ngoài phòng (outside_team) nếu có, hỏi người dùng đồng ý rồi mới gọi lại với confirm=true.",
    }


def _emails(raw: list[str] | None) -> list[str]:
    """Service call: clean, unique e-mail list."""
    return sorted({e.strip().lower() for e in raw or [] if "@" in e})


def create_doc_impl(
    path: str, folder: str, email: str, team: str, share_with: list[str] | None, content: str = ""
) -> dict:
    """Service call: Markdown -> Lark Doc in the user's (or team's) folder."""
    from services.file_link_mcp import lark_docs
    from services.file_link_mcp import lark_workspace as lw

    resolved, text = _read_markdown(path, content)
    if resolved is None:
        return _error(text)
    if "@" not in (email or ""):
        return _error("cần email người dùng hiện tại")
    try:
        target = lw.folder_for(folder=folder, email=email, team=team)
        title, body = lark_docs.split_title(text, resolved.stem)
        doc = lark_docs.create(body, title, target["token"], email, share_with if folder == "team" else None)
    except Exception as exc:  # noqa: BLE001 — tool failures are data
        logger.warning("create doc failed: %s", exc)
        return _error(f"không tạo được Lark Docs: {str(exc)[:300]}")
    out = {
        "delivered_via": "doc",
        **doc,
        "folder": target["name"],
        "note": "Người dùng và bot cùng sửa file này. Lần sau dùng workspace_files (read / update), không tạo file mới.",
    }
    if folder != "team" and share_with:
        out["not_shared_with"] = share_with
        out["note"] += " Chưa chia sẻ cho người khác: dùng workspace_files(action='share')."
    return out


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
    as_doc: bool = False,
    confirm: bool = False,
    content: str = "",
) -> dict:
    """Deliver a file from the output directory to the Lark user.

    path: file name or path inside the output directory
    (e.g. ``bao-cao.xlsx`` or ``/home/node/output/bao-cao.xlsx``).
    content: the whole text of the file, when you have no output directory;
    path is then just its name (``bao-cao.csv``, ``bao-cao.md``).
    destination: ``auto`` (default: drive, then chat, then link),
    ``drive`` (Lark Drive folder, durable), ``chat`` (file message in the
    chat, needs chat_id), ``link`` (download link, expires in 24 h).
    email: the current user's requester code, copied as is from the "Người
    dùng hiện tại" line (their email when that line has no code).
    folder: ``personal`` (needs email) or ``team`` (needs team,
    the user's own Dept, e.g. "GBP"; share_with = recipients' emails).
    Only the user and these recipients can open the file.
    as_excel: write a plain UTF-8 CSV and pass as_excel=true to deliver it
    as .xlsx (header row bold, numbers as numbers) - no Excel library needed.
    as_doc: write Markdown (.md, first line ``# Title``, ``##`` sections) and
    pass as_doc=true to create a Lark Doc the user and the bot edit together;
    read or change it later with ``workspace_files``. folder=team answers
    ``needs_confirm`` first: ask the user, then call again with confirm=true.
    Tell the user how it was delivered (``delivered_via``) and give the
    ``url`` when there is one; mention ``fallback_errors`` only if all failed.
    """
    try:
        email = requester_token.resolve(email)
    except requester_token.Refused as exc:
        return _error(str(exc))
    return deliver_impl(path, destination, folder, email, team, share_with, chat_id, as_excel, as_doc, confirm, content)


def workspace_files_impl(
    action: str = "list",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    name: str = "",
    limit: int = 20,
    section: str = "",
    path: str = "",
    share_with: list[str] | None = None,
    can_edit: bool = False,
    confirm: bool = False,
    content: str = "",
    as_text: bool = False,
) -> dict:
    """Service call: files and shared Docs in a user's / team's Drive folder."""
    from services.file_link_mcp import lark_workspace as lw

    try:
        if action == "fetch" and path and as_text:
            return _chat_file(path, email)
        target = lw.folder_for(folder=folder, email=email, team=team)
        items = lw.list_files(target["token"])
        if folder == "team":
            items = _only_mine(items, email)
        if action == "list":
            return {
                "folder": target["name"],
                **({"folder_url": target["url"]} if folder != "team" else {}),
                "count": len(items),
                "files": items[: max(1, min(int(limit or 20), 100))],
                "hint": "Chỉ gồm báo cáo nhóm đã gửi cho người này."
                if folder == "team"
                else "Người dùng bỏ file vào thư mục này (Lark Drive > Được chia sẻ với tôi).",
            }
        if action in ("read", "update", "share"):
            return _doc_action(action, items, target["name"], name, section, path, share_with, can_edit, confirm, content)
        if action != "fetch":
            return _error("action must be list, fetch, read, update or share")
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
            **(_text_of(out) if as_text else {}),
        }
    except Exception as exc:  # noqa: BLE001 — tool failures are data
        return _error(f"workspace_files failed: {str(exc)[:400]}")


def _text_of(file: Path) -> dict:
    """Service call: a file's text for the answer, or why there is none."""
    from services.file_link_mcp import file_text

    try:
        return file_text.extract(file)
    except Exception as exc:  # noqa: BLE001 — a broken file is an answer
        return {"text_error": f"không đọc được nội dung file: {str(exc)[:200]}"}


def _chat_file(path: str, email: str) -> dict:
    """Service call: text of a file this person sent in the chat before.

    lark-frame saves those under ``chat/<email>/``; nobody else's are readable."""
    if "@" not in (email or ""):
        return _error("cần email người dùng hiện tại")
    raw = path.strip().removeprefix(_BOT_INPUT_PREFIX).lstrip("/")
    own = (INPUT_DIR / "chat" / _FRAME_UNSAFE.sub("-", email.strip().lower())).resolve()
    file = (INPUT_DIR / raw).resolve()
    if own not in file.parents or not file.is_file():
        return _error("không thấy file này trong các file bạn đã gửi, nhờ người dùng gửi lại")
    return {"fetched": file.name, "size": file.stat().st_size, **_text_of(file)}


def _only_mine(items: list[dict], email: str) -> list[dict]:
    """Service call: team files this person was given, with their permission."""
    from concurrent.futures import ThreadPoolExecutor

    from services.file_link_mcp import crm_people
    from services.file_link_mcp import lark_workspace as lw

    open_id = str(crm_people.person(email).get("open_id") or "")

    def mine(f: dict) -> str:
        try:
            return lw.access(f["token"], f["type"], open_id, email)
        except lw.LarkError as exc:
            logger.warning("access check failed for a team file: %s", exc)
            return ""

    files = [f for f in items if f.get("type") != "folder"][:100]
    with ThreadPoolExecutor(8) as pool:
        perms = list(pool.map(mine, files))
    return [{**f, "permission": p} for f, p in zip(files, perms) if p]


def _doc_action(
    action: str,
    items: list[dict],
    folder_name: str,
    name: str,
    section: str,
    path: str,
    share_with: list[str] | None,
    can_edit: bool,
    confirm: bool,
    content: str = "",
) -> dict:
    """Service call: read / update a Lark Doc, share any file of this folder."""
    from services.file_link_mcp import lark_docs
    from services.file_link_mcp import lark_workspace as lw

    kinds = ("docx", "file") if action == "share" else ("docx",)
    docs = [f for f in items if f.get("type") in kinds]
    wanted = (name or "").strip().lower()
    # A pasted link or token names one Doc; it still has to be in this folder.
    pick = [f for f in docs if wanted and str(f.get("token")).lower() in wanted]
    pick = pick or [f for f in docs if wanted == str(f.get("name", "")).lower()]
    pick = pick or [f for f in docs if wanted in str(f.get("name", "")).lower()]
    if not pick:
        return _error(f"không thấy file '{name}' trong {folder_name}. Đang có: " + ("; ".join(str(f["name"]) for f in docs[:10]) or "chưa có file nào"))
    if len(pick) > 1 and action != "read":
        return _error("nhiều file khớp, hỏi người dùng rồi truyền name = link của đúng một file: " + "; ".join(f"{f['name']} ({f['url']})" for f in pick[:6]))
    doc = pick[0]
    if action != "read" and doc.get("permission") == "view":
        return _error("người dùng chỉ có quyền xem file này, không sửa hay chia sẻ được")
    head = {"file": doc["name"], "url": doc["url"]}
    if action == "read":
        out = {**head, **lark_docs.read(doc["token"], section)}
        if len(pick) > 1:
            out["also_matching"] = [f"{f['name']} ({f['url']})" for f in pick[1:6]]
        return out
    if action == "update":
        resolved, text = _read_markdown(path or "section.md", content)
        if resolved is None:
            return _error(text)
        return {**head, **lark_docs.update(doc["token"], section, text, confirm)}
    emails, perm = _emails(share_with), "edit" if can_edit else "view"
    if not emails:
        return _error("cần share_with = email những người nhận")
    if not confirm:
        return {
            **head,
            "needs_confirm": True,
            "will_share_with": emails,
            "permission": perm,
            "note": "CHƯA chia sẻ. Những người này sẽ thấy mọi số liệu trong file, không theo quyền trên Base. Hỏi người dùng đồng ý rồi mới gọi lại với confirm=true.",
        }
    shared, failed = [], {}
    for person in emails:
        try:
            lw.share(doc["token"], person, perm=perm, kind=doc["type"])
            shared.append(person)
        except lw.LarkError as exc:
            failed[person] = str(exc)[:200]
    return {**head, "shared_with": shared, "permission": perm, "failed": failed}


@mcp.tool()
def workspace_files(
    action: str = "list",
    folder: str = "personal",
    email: str = "",
    team: str = "",
    name: str = "",
    limit: int = 20,
    section: str = "",
    path: str = "",
    share_with: list[str] | None = None,
    can_edit: bool = False,
    confirm: bool = False,
    content: str = "",
    as_text: bool = False,
) -> dict:
    """Files in the user's Lark Drive folder, and reports edited together.

    action: ``list`` (newest first, with folder_url to give the user) or
    ``fetch`` (download the newest file whose name contains ``name``; online
    Sheets/Docs/Base are exported to xlsx/docx) -> returns ``path`` under
    /home/node/input to read. email: the current user's requester code,
    copied as is from the "Người dùng hiện tại" line (their email when that
    line has no code). folder: ``personal`` or ``team`` (team = Dept, e.g. "GBP"). The folder is created and
    shared on first use, so ``list`` also tells a new user where to put files.
    Without a file system of your own: as_text=true returns the content as
    ``text`` (Excel as CSV, Word, PDF, text files); with it, ``fetch`` and
    ``path`` = the path given when the user sent a file in the chat reads that file again;
    ``update`` takes the new section as ``content`` instead of ``path``.

    Lark Docs in that folder (``name`` = part of the title, or its link):
    ``read`` (current content by section, ``edited_by_user`` per section;
    ``section`` = one heading only), ``update`` (replace ONE ``section`` with
    the Markdown file at ``path`` in the output directory; an unknown section
    is added at the end), ``share`` (also Excel/other files: only the
    ``share_with`` emails get access, view unless can_edit=true).
    folder=team shows only the files that were sent to this ``email``.
    ``needs_confirm`` in the answer means nothing was done: show the user
    what would change or who would see it, and call again with confirm=true
    only after they agree.
    """
    try:
        email = requester_token.resolve(email)
    except requester_token.Refused as exc:
        return _error(str(exc))
    return workspace_files_impl(action, folder, email, team, name, limit, section, path, share_with, can_edit, confirm, content, as_text)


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
