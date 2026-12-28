"""Reports as Lark Docs that the user and the bot edit together.

The bot creates a Doc from Markdown (Drive import), reads it by section and
replaces one section at a time (docs_ai API); it never rewrites a whole Doc.

Lark merges writes based on an old revision instead of refusing them, so the
protection of the user's text lives here: after each write we keep a
fingerprint of every block the bot wrote (one small JSON per Doc in
``STATE_DIR``). A block that is new, changed, commented or missing compared
with that record is the user's work, and ``update`` asks before replacing it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from services.file_link_mcp.lark_workspace import LarkError, _call, grant_only

STATE_DIR = Path(
    os.environ.get("FILE_LINK_DOC_STATE_DIR")
    or Path(os.environ.get("FILE_LINK_INPUT_DIR", "/input")) / ".docs"
)
MAX_MD_BYTES = 1024 * 1024
MAX_READ_CHARS = 20000
_HEADING = re.compile(r"^h([1-9])$")
# Layout only: Lark sets or renumbers these by itself.
_LAYOUT_ATTRS = {"id", "width", "vertical-align", "seq", "seq-marker"}
_write_lock = threading.Lock()


# ---------------------------------------------------------------- Markdown


def split_title(markdown: str, fallback: str) -> tuple[str, str]:
    """(title, body): a leading ``# Heading`` becomes the Doc title."""
    text = markdown.lstrip("\ufeff\n\r ")
    first, _, rest = text.partition("\n")
    m = re.match(r"^#\s+(.+?)\s*#*\s*$", first)
    return (m.group(1), rest.lstrip("\n")) if m else (fallback, text)


# ---------------------------------------------------------------- reading


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    return re.sub(r"\s+", " ", text).strip(" #:.")


def _fingerprint(el: ET.Element) -> str:
    """Hash of a block's text and formatting, without ids and layout."""

    def walk(e: ET.Element) -> list:
        attrs = sorted((k, v) for k, v in e.attrib.items() if k not in _LAYOUT_ATTRS)
        return [e.tag, attrs, e.text or "", [[walk(c), c.tail or ""] for c in e]]

    raw = json.dumps(walk(el), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _text(el: ET.Element, depth: int = 0) -> str:
    """Readable text of one block (tables as ``a | b`` rows)."""
    if el.tag == "table":
        rows = []
        for tr in el.iter("tr"):
            rows.append(" | ".join(" ".join("".join(c.itertext()).split()) for c in tr))
        return "\n".join(rows)
    if el.tag in ("ul", "ol"):
        return "\n".join(_text(li, depth) for li in el)
    if el.tag == "li":
        own = (el.text or "") + "".join(
            "".join(c.itertext()) + (c.tail or "") for c in el if c.tag not in ("ul", "ol")
        )
        nested = [_text(c, depth + 1) for c in el if c.tag in ("ul", "ol")]
        return "\n".join(["  " * depth + "- " + own.strip(), *nested])
    if el.tag == "hr":
        return "---"
    text = "".join(el.itertext()).strip()
    return text or f"[{el.tag}]"


def _blocks(parent: ET.Element) -> list[ET.Element]:
    """Top-level blocks; wrappers without an id (ul, ol) give their items."""
    out: list[ET.Element] = []
    for el in parent:
        if el.tag == "title":
            continue
        out += [el] if el.get("id") else _blocks(el)
    return out


def load(token: str) -> dict:
    """Current Doc: ``{title, revision, blocks: [{id, level, text, hash}]}``."""
    data = _call(
        "POST",
        f"/open-apis/docs_ai/v1/documents/{token}/fetch",
        json_body={
            "format": "xml",
            "export_option": {"export_block_id": True},
            "extra_param": json.dumps({"include_comments": True}),
        },
    )
    doc = data.get("document") or {}
    try:
        root = ET.fromstring(f"<root>{doc.get('content') or ''}</root>")
    except ET.ParseError as exc:
        raise LarkError(f"không đọc được nội dung Docs ({exc})") from exc
    blocks = []
    for el in _blocks(root):
        m = _HEADING.match(el.tag)
        blocks.append(
            {"id": el.get("id"), "level": int(m.group(1)) if m else 0, "text": _text(el), "hash": _fingerprint(el)}
        )
    title = root.find("title")
    return {
        "title": "".join(title.itertext()) if title is not None else "",
        "revision": doc.get("revision_id"),
        "blocks": blocks,
    }


def sections(doc: dict) -> list[dict]:
    """Sections: a heading and what follows, up to the next heading of the
    same or a higher level. Text before the first heading has heading ""."""
    blocks = doc["blocks"]
    out = []
    if blocks and not blocks[0]["level"]:
        end = next((i for i, b in enumerate(blocks) if b["level"]), len(blocks))
        out.append({"heading": "", "level": 0, "head_id": "", "body": blocks[:end]})
    for i, b in enumerate(blocks):
        if b["level"]:
            end = next(
                (j for j in range(i + 1, len(blocks)) if 0 < blocks[j]["level"] <= b["level"]), len(blocks)
            )
            out.append({"heading": b["text"], "level": b["level"], "head_id": b["id"], "body": blocks[i + 1 : end]})
    return out


def find_section(doc: dict, wanted: str) -> dict | None:
    """Section by heading: exact first, then a single partial match."""
    key = _norm(wanted)
    named = [s for s in sections(doc) if s["heading"]]
    exact = [s for s in named if _norm(s["heading"]) == key]
    hits = exact or [s for s in named if key and key in _norm(s["heading"])]
    if len(hits) > 1:
        raise LarkError("nhiều mục khớp: " + "; ".join(s["heading"] for s in hits[:6]) + ". Ghi đúng tên một mục")
    return hits[0] if hits else None


# ---------------------------------------------------------------- what the bot wrote


def _state_path(token: str) -> Path:
    return STATE_DIR / f"{re.sub(r'[^A-Za-z0-9]', '', token)}.json"


def _load_state(token: str) -> dict:
    try:
        return json.loads(_state_path(token).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _owners(doc: dict) -> dict[str, str]:
    """Block id -> id of the nearest heading above it."""
    owner, out = "", {}
    for b in doc["blocks"]:
        if b["level"]:
            owner = b["id"]
        out[b["id"]] = owner
    return out


def _save_state(token: str, doc: dict, written: set[str], previous: dict) -> None:
    """Record ``written`` blocks; keep older records except those replaced."""
    owners = _owners(doc)
    state = dict(previous)
    for b in doc["blocks"]:
        if b["id"] in written:
            state[b["id"]] = [b["hash"], owners[b["id"]]]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = _state_path(token)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(path)


def user_changes(section: dict, doc: dict, state: dict) -> list[str]:
    """What in this section is not as the bot left it (empty = untouched)."""
    changes = []
    for b in section["body"]:
        known = state.get(b["id"])
        if known is None:
            changes.append(f"thêm: {b['text'][:200]}")
        elif known[0] != b["hash"]:
            changes.append(f"sửa hoặc bình luận: {b['text'][:200]}")
    present = {b["id"] for b in doc["blocks"]}
    heads = {section["head_id"], *(b["id"] for b in section["body"] if b["level"])}
    gone = [i for i, (_, owner) in state.items() if owner in heads and i not in present]
    if gone:
        changes.append(f"xóa {len(gone)} đoạn bot đã viết")
    return changes


# ---------------------------------------------------------------- writing


def create(markdown: str, title: str, folder_token: str, owner: str, editors: list[str] | None = None) -> dict:
    """New Doc in ``folder_token`` from Markdown, through a Drive import.

    Only ``owner`` and ``editors`` (emails) can open it; without the owner's
    access the Doc is deleted again."""
    data = markdown.encode("utf-8")
    name = re.sub(r"[\\/:*?\"<>|\r\n]+", "-", title).strip()[:100] or "Báo cáo"
    up = _call(
        "POST",
        "/open-apis/drive/v1/medias/upload_all",
        fields={
            "file_name": f"{name}.md",
            "parent_type": "ccm_import_open",
            "size": str(len(data)),
            "extra": json.dumps({"obj_type": "docx", "file_extension": "md"}),
            "file": ("report.md", data),
        },
    )
    ticket = _call(
        "POST",
        "/open-apis/drive/v1/import_tasks",
        json_body={
            "file_extension": "md",
            "file_token": up["file_token"],
            "type": "docx",
            "file_name": name,
            "point": {"mount_type": 1, "mount_key": folder_token},
        },
    )["ticket"]
    for _ in range(40):
        result = _call("GET", f"/open-apis/drive/v1/import_tasks/{ticket}").get("result") or {}
        status = result.get("job_status")
        if status == 0 and result.get("token"):
            break
        if status not in (None, 0, 1, 2):
            raise LarkError(f"Lark không tạo được Docs: {result.get('job_error_msg') or status}")
        time.sleep(1)
    else:
        raise LarkError("tạo Docs quá thời gian")
    token = result["token"]
    not_shared = grant_only(token, "docx", owner, editors)
    doc = load(token)
    _save_state(token, doc, {b["id"] for b in doc["blocks"]}, {})
    out = {"token": token, "url": result.get("url") or "", "title": name, "sections": outline(doc)}
    return {**out, "share_failed": not_shared} if not_shared else out


def _put(token: str, revision: int, **body) -> list:
    data = _call(
        "PUT",
        f"/open-apis/docs_ai/v1/documents/{token}",
        json_body={"format": "markdown", "revision_id": revision, **body},
    )
    if data.get("result") != "success":
        raise LarkError(f"Lark chỉ ghi được một phần ({data.get('result')}): {str(data.get('warnings'))[:200]}")
    return data.get("warnings") or []


def outline(doc: dict) -> list[str]:
    return [s["heading"] for s in sections(doc) if s["heading"]]


def read(token: str, section: str = "") -> dict:
    """The Doc by section, saying which ones the user has touched."""
    doc, state = load(token), _load_state(token)
    if section:
        one = find_section(doc, section)
        if one is None:
            raise LarkError(f"không có mục '{section}'. Các mục: " + "; ".join(outline(doc)))
        chosen = [one]
    else:
        chosen = sections(doc)
    left, out = MAX_READ_CHARS, []
    for s in chosen:
        # Whole-Doc read: sub-headings are listed on their own, no repeats.
        body = s["body"]
        if not section:
            body = body[: next((i for i, b in enumerate(body) if b["level"]), len(body))]
        text = "\n".join(b["text"] for b in body)
        item = {
            "heading": s["heading"],
            "level": s["level"],
            "edited_by_user": bool(user_changes({**s, "body": body}, doc, state)),
            "text": text[:left],
        }
        if len(text) > left:
            item["truncated"] = True
        left = max(0, left - len(text))
        out.append(item)
    return {"title": doc["title"], "revision": doc["revision"], "sections": out}


def update(token: str, section: str, markdown: str, confirm: bool = False) -> dict:
    """Replace one section's content (heading kept), or add it at the end."""
    heading = section.strip().lstrip("#").strip()
    if not heading:
        raise LarkError("cần tên mục (section) để sửa")
    lines = markdown.strip("\ufeff\n\r ").split("\n")
    if re.match(r"^#{1,9}\s", lines[0]) and _norm(lines[0].lstrip("#")) == _norm(heading):
        lines = lines[1:]
    content = "\n".join(lines).strip("\n")
    if not content.strip():
        raise LarkError("nội dung mới đang trống")
    with _write_lock:
        doc, state = load(token), _load_state(token)
        before = {b["id"] for b in doc["blocks"]}
        target = find_section(doc, heading)
        plain = target is None and any(
            not b["level"] and _norm(b["text"]) == _norm(heading) for b in doc["blocks"]
        )
        if plain and not confirm:
            return {
                "needs_confirm": True,
                "section": heading,
                "sections": outline(doc),
                "note": f"CHƯA ghi gì. Docs có dòng '{heading}' nhưng dòng này không còn là tiêu đề nên không phải một mục. "
                "Nhờ người dùng đổi dòng đó lại thành tiêu đề rồi gọi lại như cũ; "
                "hoặc nếu họ đồng ý thêm một mục mới trùng tên ở cuối Docs thì gọi lại với confirm=true.",
            }
        if target is None:
            _put(token, doc["revision"], command="block_insert_after", block_id="-1", content=f"## {heading}\n\n{content}\n")
            action = "added"
        else:
            changes = user_changes(target, doc, state)
            if changes and not confirm:
                return {
                    "needs_confirm": True,
                    "section": target["heading"],
                    "user_changes": changes[:10],
                    "current_text": "\n".join(b["text"] for b in target["body"])[:4000],
                    "note": "CHƯA ghi gì. Người dùng đã sửa mục này: cho họ xem nội dung sẽ thay, hỏi đồng ý rồi mới gọi lại với confirm=true.",
                }
            body = target["body"]
            if body:
                span = (
                    {"block_id": body[0]["id"]}
                    if len(body) == 1
                    else {"start_block_id": body[0]["id"], "end_block_id": body[-1]["id"]}
                )
                _put(token, doc["revision"], command="block_replace", content=content, **span)
            else:
                _put(token, doc["revision"], command="block_insert_after", block_id=target["head_id"], content=content)
            action = "replaced"
            heads = {target["head_id"], *(b["id"] for b in body if b["level"])}
            state = {i: v for i, v in state.items() if v[1] not in heads or i == target["head_id"]}
        after = load(token)
        _save_state(token, after, {b["id"] for b in after["blocks"]} - before, state)
    return {
        "action": action,
        "section": target["heading"] if target else heading,
        "revision": after["revision"],
        "sections": outline(after),
    }
