"""Readable text of a file, for bots that have no file system of their own."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

MAX_CHARS = 40_000
_PLAIN = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".log"}
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# A .docx is a zip: never unpack more than this from one.
_MAX_XML_BYTES = 30 * 1024 * 1024


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1258"):
        try:
            return data.decode(encoding)
        except UnicodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _xlsx(path: Path, budget: int) -> str:
    """Every sheet as CSV under its name, with the real number of rows."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    used = 0
    for sheet in book.worksheets:
        out, rows, shown = io.StringIO(), 0, 0
        writer = csv.writer(out)
        for row in sheet.iter_rows(values_only=True):
            if not any(v is not None for v in row):
                continue
            rows += 1
            if used + out.tell() < budget:
                writer.writerow(["" if v is None else v for v in row])
                shown = rows
        note = f"{rows} dòng" + (f", chỉ hiện {shown} dòng đầu" if shown < rows else "")
        parts.append(f"## Sheet {sheet.title} ({note})\n{out.getvalue()}")
        used += out.tell()
    book.close()
    return "\n".join(parts)


def _docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > _MAX_XML_BYTES:
            raise ValueError("file Word quá lớn")
        raw = z.read(info)
    if b"<!DOCTYPE" in raw[:2000]:
        raise ValueError("file Word không hợp lệ")
    lines = []
    for p in ET.fromstring(raw).iter(f"{_W}p"):
        lines.append("".join(t.text or "" for t in p.iter(f"{_W}t")))
    return "\n".join(line for line in lines if line.strip())


def _pdf(path: Path, budget: int) -> str:
    from pypdf import PdfReader

    out, used = [], 0
    pages = PdfReader(path).pages
    for i, page in enumerate(pages, 1):
        text = (page.extract_text() or "").strip()
        out.append(f"## Trang {i}/{len(pages)}\n{text}")
        used += len(text)
        if used > budget:
            break
    if not used:
        raise ValueError("PDF không có chữ đọc được (bản scan), nhờ người dùng gửi lại trong chat")
    return "\n".join(out)


def extract(path: Path, max_chars: int = MAX_CHARS) -> dict:
    """``{text, truncated}``; ValueError says why a file cannot be read."""
    kind = path.suffix.lower()
    if kind in _PLAIN:
        text = _decode(path.read_bytes())
    elif kind == ".xlsx":
        text = _xlsx(path, max_chars)
    elif kind == ".docx":
        text = _docx(path)
    elif kind == ".pdf":
        text = _pdf(path, max_chars)
    else:
        raise ValueError(f"chưa đọc được loại file {kind or '(không đuôi)'}")
    cut = len(text) > max_chars
    return {"text": text[:max_chars], "truncated": cut}
