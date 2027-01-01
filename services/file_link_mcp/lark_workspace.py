"""Lark side of file-link: shared Drive workspace + files in chat.

The CRM Lark app (tenant token, LARK_CRM_APP_ID / LARK_CRM_APP_SECRET[_FILE])
owns one folder tree in its own Drive space, created on first use:

    Agent_CRM/
      Nhóm - <team>/        never shared itself; each file only with its recipients
      Cá nhân/<email>/      shared (edit) with that user only

Users see the folders under "Shared with me" and can drop files in them;
the bot lists / fetches those files (``list_files`` / ``fetch``) and
delivers its own files there (``upload``) or straight into a chat
(``send_to_chat``). Everything returns data or raises LarkError: the MCP
layer turns errors into fallbacks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote

import urllib3

logger = logging.getLogger(__name__)

DOMAIN = os.environ.get("LARK_DOMAIN", "https://open.larksuite.com")
ROOT_NAME = os.environ.get("FILE_LINK_DRIVE_ROOT", "Agent_CRM")
PERSONAL_PARENT = "Cá nhân"
TEAM_PREFIX = "Nhóm - "
DRIVE_MAX_BYTES = 20 * 1024 * 1024  # upload_all limit
CHAT_MAX_BYTES = 30 * 1024 * 1024  # im/v1/files limit
EXPORT_EXT = {"sheet": "xlsx", "bitable": "xlsx", "docx": "docx", "doc": "docx"}

_http = urllib3.PoolManager(maxsize=8, timeout=urllib3.Timeout(connect=5.0, read=60.0), retries=False)
_lock = threading.Lock()
_token: dict = {}
_folders: dict[str, str] = {}  # path -> folder token (process cache)
_shared: set[tuple[str, str]] = set()  # (folder token, email) already granted


class LarkError(RuntimeError):
    """A Lark call failed (scope, limit, network); message is user-safe."""


def _secret() -> str:
    value = os.environ.get("LARK_CRM_APP_SECRET", "")
    path = os.environ.get("LARK_CRM_APP_SECRET_FILE", "")
    if not value and path and Path(path).is_file():
        value = Path(path).read_text(encoding="utf-8").strip()
    return value


def configured() -> bool:
    return bool(os.environ.get("LARK_CRM_APP_ID") and _secret())


def _tenant_token() -> str:
    with _lock:
        if _token.get("v") and _token.get("exp", 0) > time.time() + 60:
            return _token["v"]
    if not configured():
        raise LarkError("Lark app chưa cấu hình (LARK_CRM_APP_ID / LARK_CRM_APP_SECRET)")
    r = _http.request(
        "POST",
        f"{DOMAIN}/open-apis/auth/v3/tenant_access_token/internal",
        body=json.dumps({"app_id": os.environ["LARK_CRM_APP_ID"], "app_secret": _secret()}),
        headers={"Content-Type": "application/json"},
    )
    body = json.loads(r.data or b"{}")
    if body.get("code") != 0:
        raise LarkError(f"không lấy được tenant token (code {body.get('code')})")
    with _lock:
        _token.update(v=body["tenant_access_token"], exp=time.time() + int(body.get("expire") or 7200))
    return _token["v"]


def _call(method: str, path: str, *, json_body=None, fields=None, raw=False):
    headers = {"Authorization": f"Bearer {_tenant_token()}"}
    kwargs: dict = {"headers": headers}
    if fields is not None:
        kwargs["fields"] = fields  # multipart
    elif json_body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
        kwargs["body"] = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    r = _http.request(method, f"{DOMAIN}{path}", **kwargs)
    if raw:
        if r.status != 200 or r.headers.get("Content-Type", "").startswith("application/json"):
            try:
                body = json.loads(r.data or b"{}")
            except ValueError:
                body = {}
            raise LarkError(f"{path.split('?')[0]}: HTTP {r.status} code={body.get('code')} {str(body.get('msg'))[:120]}")
        return r.data
    try:
        body = json.loads(r.data or b"{}")
    except ValueError as exc:
        raise LarkError(f"{path}: HTTP {r.status}") from exc
    if r.status != 200 or body.get("code") != 0:
        raise LarkError(f"{path.split('?')[0]}: code={body.get('code')} {str(body.get('msg'))[:160]}")
    return body.get("data") or {}


# ---------------------------------------------------------------- folders


def _children(folder_token: str) -> list[dict]:
    out, page = [], ""
    while True:
        q = f"folder_token={folder_token}&page_size=200" + (f"&page_token={page}" if page else "")
        data = _call("GET", f"/open-apis/drive/v1/files?{q}")
        out += data.get("files") or []
        page = data.get("next_page_token") or ""
        if not data.get("has_more") or not page:
            return out


def _child_folder(parent: str, name: str) -> str:
    key = f"{parent}/{name}"
    if key in _folders:
        return _folders[key]
    for f in _children(parent):
        if f.get("type") == "folder" and f.get("name") == name:
            _folders[key] = f["token"]
            return f["token"]
    data = _call("POST", "/open-apis/drive/v1/files/create_folder", json_body={"name": name, "folder_token": parent})
    _folders[key] = data["token"]
    return data["token"]


def _root() -> str:
    if "/" not in _folders:
        _folders["/"] = _call("GET", "/open-apis/drive/explorer/v2/root_folder/meta")["token"]
    return _child_folder(_folders["/"], ROOT_NAME)


def _clean(name: str) -> str:
    return re.sub(r"[\\/:*?\"<>|]+", "-", name).strip()[:60] or "?"


def share(token: str, email: str, perm: str = "edit", kind: str = "folder") -> None:
    """Grant one user (by email) access; folder grants are cached per process."""
    email = (email or "").strip().lower()
    if not email or (token, email) in _shared:
        return
    try:
        _call(
            "POST",
            f"/open-apis/drive/v1/permissions/{token}/members?type={kind}&need_notification=false",
            json_body={"member_type": "email", "member_id": email, "perm": perm, "type": "user"},
        )
    except LarkError as exc:
        if "1063003" not in str(exc) and "already" not in str(exc).lower():  # already a member
            raise
        if kind != "folder" and perm == "edit":  # may have had view only
            _call(
                "PUT",
                f"/open-apis/drive/v1/permissions/{token}/members/{quote(email)}?type={kind}&need_notification=false",
                json_body={"member_type": "email", "perm": perm, "type": "user"},
            )
    if kind == "folder":
        _shared.add((token, email))


def grant_only(token: str, kind: str, owner: str, editors: list[str] | None = None) -> dict:
    """Make a new file open only to ``owner`` and ``editors`` (emails).

    Lark's default lets everyone in the company who has the link read a new
    file. When that cannot be closed, or the owner gets no access, the file is
    deleted. Returns ``{email: reason}`` for editors that could not be added.
    """
    try:
        _call(
            "PATCH",
            f"/open-apis/drive/v2/permissions/{token}/public?type={kind}",
            json_body={
                "link_share_entity": "closed",
                "external_access_entity": "closed",
                "manage_collaborator_entity": "collaborator_can_edit",
            },
        )
        share(token, owner, kind=kind)
    except Exception as exc:
        try:
            _call("DELETE", f"/open-apis/drive/v1/files/{token}?type={kind}")
        except Exception as again:  # noqa: BLE001 — say it, someone must remove it
            raise LarkError(f"không đặt được quyền và CHƯA xóa được file {token} ({again})") from exc
        raise LarkError(f"không đặt được quyền của file nên đã xóa ({exc})") from exc
    failed = {}
    for person in editors or []:
        try:
            share(token, person, kind=kind)
        except LarkError as exc:
            failed[person] = str(exc)[:200]
    return failed


def access(token: str, kind: str, open_id: str, email: str) -> str:
    """This person's own permission on a file now (``""`` = none)."""
    items = _call("GET", f"/open-apis/drive/v1/permissions/{token}/members?type={kind}").get("items") or []
    ids = {i.lower() for i in (open_id, email) if i}
    perms = {str(i.get("perm")) for i in items if str(i.get("member_id") or "").lower() in ids}
    return next((p for p in ("full_access", "edit", "view") if p in perms), "")


def folder_for(*, folder: str, email: str = "", team: str = "") -> dict:
    """The personal folder (shared with its user) or a team folder.

    Lark has no API for a folder's sharing settings, so its user can invite
    others to it; each file the bot makes is closed on its own (``grant_only``).

    A team folder is the bot's own: sharing it would open every report in it,
    so people only get the files sent to them (``grant_only``)."""
    root = _root()
    if folder == "team":
        if not team:
            raise LarkError("folder=team cần tên team (ví dụ Dept: GBP)")
        token = _child_folder(root, TEAM_PREFIX + _clean(team))
        label = TEAM_PREFIX + _clean(team)
    else:
        if "@" not in (email or ""):
            raise LarkError("folder=personal cần email người dùng")
        token = _child_folder(_child_folder(root, PERSONAL_PARENT), _clean(email.lower()))
        share(token, email)
        label = f"{PERSONAL_PARENT}/{email.lower()}"
    return {"token": token, "name": label, "url": folder_url(token)}


def folder_url(token: str) -> str:
    base = os.environ.get("LARK_WEB_DOMAIN", "").rstrip("/")
    if base:
        return f"{base}/drive/folder/{token}"
    return _lark_url(token, "folder") or f"lark://drive/folder/{token}"


# ---------------------------------------------------------------- files


def upload(path: Path, folder_token: str, owner: str, editors: list[str] | None = None) -> dict:
    """Upload a file that only ``owner`` and ``editors`` can open."""
    data = path.read_bytes()
    if len(data) > DRIVE_MAX_BYTES:
        raise LarkError(f"file {len(data)} bytes, quá giới hạn Drive 20MB")
    up = _call(
        "POST",
        "/open-apis/drive/v1/files/upload_all",
        fields={
            "file_name": path.name,
            "parent_type": "explorer",
            "parent_node": folder_token,
            "size": str(len(data)),
            "file": (path.name, data),
        },
    )
    token = up["file_token"]
    failed = grant_only(token, "file", owner, editors)
    return {"file_token": token, "url": file_url(token), "share_failed": failed}


def _lark_url(token: str, kind: str) -> str:
    """The web link as Lark gives it (``""`` when it does not)."""
    try:
        metas = _call(
            "POST",
            "/open-apis/drive/v1/metas/batch_query",
            json_body={"request_docs": [{"doc_token": token, "doc_type": kind}], "with_url": True},
        ).get("metas") or []
    except LarkError:
        return ""
    return str(metas[0].get("url") or "") if metas else ""


def file_url(token: str) -> str:
    url = _lark_url(token, "file")
    if url:
        return url
    base = os.environ.get("LARK_WEB_DOMAIN", "").rstrip("/")
    return f"{base}/file/{token}" if base else token


def send_to_chat(path: Path, chat_id: str) -> dict:
    data = path.read_bytes()
    if len(data) > CHAT_MAX_BYTES:
        raise LarkError(f"file {len(data)} bytes, quá giới hạn gửi chat 30MB")
    ext = path.suffix.lower().lstrip(".")
    file_type = {"pdf": "pdf", "doc": "doc", "docx": "doc", "xls": "xls", "xlsx": "xls", "csv": "xls", "ppt": "ppt", "pptx": "ppt"}.get(ext, "stream")
    key = _call("POST", "/open-apis/im/v1/files", fields={"file_type": file_type, "file_name": path.name, "file": (path.name, data)})["file_key"]
    msg = _call(
        "POST",
        "/open-apis/im/v1/messages?receive_id_type=chat_id",
        json_body={"receive_id": chat_id, "msg_type": "file", "content": json.dumps({"file_key": key})},
    )
    return {"message_id": msg.get("message_id"), "chat_id": chat_id}


def list_files(folder_token: str) -> list[dict]:
    items = []
    for f in _children(folder_token):
        items.append(
            {
                "name": f.get("name"),
                "token": f.get("token"),
                "type": f.get("type"),
                "url": f.get("url"),
                "modified": f.get("modified_time"),
            }
        )
    items.sort(key=lambda x: str(x.get("modified") or ""), reverse=True)
    return items


def fetch(file_token: str, file_type: str, name: str, dest_dir: Path) -> Path:
    """Download a Drive file (or export an online doc) into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if file_type == "file":
        data = _call("GET", f"/open-apis/drive/v1/files/{file_token}/download", raw=True)
        out = dest_dir / _clean(name)
    elif file_type in EXPORT_EXT:
        ext = EXPORT_EXT[file_type]
        ticket = _call(
            "POST",
            "/open-apis/drive/v1/export_tasks",
            json_body={"file_extension": ext, "token": file_token, "type": file_type},
        )["ticket"]
        result = {}
        for _ in range(30):
            result = _call("GET", f"/open-apis/drive/v1/export_tasks/{ticket}?token={file_token}").get("result") or {}
            if result.get("job_status") == 0 and result.get("file_token"):
                break
            if result.get("job_status") not in (None, 1, 2):
                raise LarkError(f"export lỗi: {result.get('job_error_msg') or result.get('job_status')}")
            time.sleep(1)
        else:
            raise LarkError("export quá thời gian")
        data = _call("GET", f"/open-apis/drive/v1/export_tasks/file/{result['file_token']}/download", raw=True)
        out = dest_dir / f"{_clean(Path(name).stem)}.{ext}"
    else:
        raise LarkError(f"không tải được loại {file_type} (chỉ file, sheet, bitable, docx)")
    out.write_bytes(data)
    return out
