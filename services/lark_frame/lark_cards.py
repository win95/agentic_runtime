"""Bot reply -> Lark message: markdown cards, tables, buttons, directives.

The MausBot bots answer in markdown. Lark's ``text`` message shows ``**`` and
``| … |`` as raw characters, so a rich reply is rendered as Card JSON 2.0:
markdown elements, GFM tables as card ``table`` components, long answers split
over several cards (each well under Lark's ~30 KB card limit).

Bots may end a reply with directives that the frame turns into UI:

- ``[[NUT: A | B | C]]``  one-tap choice buttons (first = primary, a "Huỷ"/
  "Hủy"/"Không" choice = danger). A tap is sent back to the bot as text.
- ``[[GOI_Y: A | B]]``   up to three suggested next messages (1-1 chats, no
  buttons in the same answer); shown as Lark follow-up bubbles.
- ``[[NGHIEN_CUU: …]]``   start a web research on this topic (deep_research.py).
- ``[[XIN_QUYEN]]``       a "Gửi yêu cầu cấp quyền" button (user not in Staff).

A fenced ``chart`` block becomes a card chart (see ``parse_chart``):

    ```chart
    type: bar
    title: Deal theo Stage
    MEETING | 12
    WON | 5
    ```

When a feature is off the directive is removed and replaced by plain text,
so a soul that emits it never leaks ``[[…]]`` to users.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# A card stays well below Lark's 30 KB request limit.
MAX_CARD_BYTES = 24_000
# One markdown element; long paragraphs are cut at line breaks.
MAX_MD_CHARS = 5_000
TABLE_PAGE_SIZE = 10
MAX_TABLE_ROWS = 100
MAX_BUTTONS = 6
# Lark refuses a card with more than 5 tables; the same is advised for charts.
MAX_PER_CARD = 5
MAX_CHART_POINTS = 60
CHART_TYPES = ("bar", "line", "pie")

_DIRECTIVE = re.compile(r"\[\[\s*(NUT|XIN_QUYEN|HOI_BOT|GOI_Y|NGHIEN_CUU)\s*(?::([^\]]*))?\]\]", re.IGNORECASE)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_CHART = re.compile(r"^[ \t]*```[ \t]*chart[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL | re.IGNORECASE)
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*)$")
_DANGER = ("huỷ", "hủy", "không", "từ chối", "cancel")

ACCESS_REQUEST_LABEL = "Gửi yêu cầu cấp quyền"
ACCESS_REQUEST_FALLBACK = "Liên hệ admin CRM để được thêm vào bảng Staff."


@dataclass
class Directives:
    text: str
    buttons: list[str] = field(default_factory=list)
    access_request: bool = False
    # [[HOI_BOT: …]] (LARK_BOT_DIALOG): request for the other bot in the group.
    ask_bot: str = ""
    follow_ups: list[str] = field(default_factory=list)
    research: str = ""


def parse_directives(output: str) -> Directives:
    """Router call: strip ``[[…]]`` directives from a bot reply."""
    found = Directives(text=output or "")
    for kind, arg in _DIRECTIVE.findall(output or ""):
        kind = kind.upper()
        if kind == "NUT":
            for label in (arg or "").split("|"):
                label = label.strip()[:40]
                if label and label not in found.buttons:
                    found.buttons.append(label)
        elif kind == "XIN_QUYEN":
            found.access_request = True
        elif kind == "HOI_BOT" and (arg or "").strip() and not found.ask_bot:
            found.ask_bot = arg.strip()[:1500]
        elif kind == "GOI_Y":
            found.follow_ups += [t.strip()[:80] for t in (arg or "").split("|") if t.strip()]
        elif kind == "NGHIEN_CUU" and (arg or "").strip():
            found.research = " ".join(arg.split())
    found.follow_ups = found.follow_ups[:3]
    found.buttons = found.buttons[:MAX_BUTTONS]
    found.text = re.sub(r"\n{3,}", "\n\n", _DIRECTIVE.sub("", output or "")).strip()
    return found


def text_fallback(d: Directives) -> str:
    """Router call: the reply as plain text when buttons are off."""
    parts = [d.text] if d.text else []
    if d.buttons:
        parts.append("Bạn trả lời: " + " / ".join(d.buttons))
    if d.access_request:
        parts.append(ACCESS_REQUEST_FALLBACK)
    return "\n\n".join(parts).strip()


def looks_rich(text: str) -> bool:
    """Router call: does the text need a card (markdown / long)?"""
    if len(text) > 600:
        return True
    return bool(
        re.search(r"\*\*|__|^\s*[-*]\s|^\s*\d+\.\s|^\s*\||^#{1,6}\s|\[[^\]]+\]\(https?://", text, re.MULTILINE)
    )


# ---------------------------------------------------------------- markdown -> elements


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip().replace("<br>", "\n") for c in re.split(r"(?<!\\)\|", line)]


def _table_element(header: list[str], rows: list[list[str]]) -> dict:
    cols = [f"c{i}" for i in range(len(header))]
    return {
        "tag": "table",
        "page_size": TABLE_PAGE_SIZE,
        "row_height": "auto",  # long deal names wrap instead of being cut
        "header_style": {"bold": True, "background_style": "grey", "text_align": "left"},
        "columns": [
            {"name": c, "display_name": (h or " ")[:60], "data_type": "lark_md", "width": "auto"}
            for c, h in zip(cols, header)
        ],
        "rows": [
            {c: (row[i] if i < len(row) else "") for i, c in enumerate(cols)}
            for row in rows[:MAX_TABLE_ROWS]
        ],
    }


def _number(raw: str) -> float | None:
    """12 | 12.5 | 1,200 | 1.200.000 | 45% -> number; None when it is not one."""
    s = raw.strip().rstrip("%").replace(" ", "").replace(",", "")
    if s.count(".") > 1:  # Vietnamese thousands separators
        s = s.replace(".", "")
    try:
        n = float(s)
    except ValueError:
        return None
    if n != n or n in (float("inf"), float("-inf")):
        return None
    return int(n) if n.is_integer() else n


def parse_chart(body: str) -> dict:
    """A ``chart`` block -> {type, title, rows: [[label, (series,) value-text]], points | None}.

    ``type: bar|line|pie`` and ``title: …`` lines, then ``label | value`` or
    ``label | series | value``. ``points`` is None when any line does not fit:
    the block is then shown as a table, never as a chart with missing data."""
    kind, title, rows = "bar", "", []
    for line in body.splitlines():
        line = line.strip().strip("|").strip()
        if not line:
            continue
        head = re.match(r"(type|title)\s*:\s*(.*)$", line, re.IGNORECASE)
        if head and "|" not in line:
            if head.group(1).lower() == "type":
                kind = head.group(2).strip().lower()
            else:
                title = head.group(2).strip()
            continue
        rows.append([c.strip() for c in line.split("|")])
    points = []
    for row in rows:
        value = _number(row[-1]) if len(row) in (2, 3) else None
        if value is None or len(row) != len(rows[0]) or (kind == "pie" and (len(row) == 3 or value < 0)):
            points = None
            break
        points.append({"x": row[0], "y": value, **({"s": row[1]} if len(row) == 3 else {})})
    if kind not in CHART_TYPES or not points or len(points) > MAX_CHART_POINTS:
        points = None
    return {"type": kind, "title": title, "rows": rows, "points": points}


def _chart_elements(body: str) -> list[dict]:
    chart = parse_chart(body)
    points, title = chart["points"], chart["title"]
    if not points:
        width = max((len(r) for r in chart["rows"]), default=0)
        if not width:
            return []
        header = (["Mục", "Giá trị"] if width == 2 else ["Mục", "Nhóm", "Giá trị"] if width == 3 else [" "] * width)
        return ([_md_element(f"**{title}**")] if title else []) + [_table_element(header, chart["rows"])]
    grouped = "s" in points[0]
    spec: dict = {
        "type": chart["type"],
        "data": {"values": points},
        "label": {"visible": len(points) <= 20},
        "legends": {"visible": grouped or chart["type"] == "pie", "orient": "bottom"},
    }
    if title:
        spec["title"] = {"text": title[:100]}
    if chart["type"] == "pie":
        spec |= {"categoryField": "x", "valueField": "y"}
    elif chart["type"] == "bar" and max(len(p["x"]) for p in points) > 8:
        # long names (Stage, people) are only readable on a horizontal bar
        spec |= {"direction": "horizontal", "xField": "y", "yField": ["x", "s"] if grouped else "x"}
    else:
        spec |= {"xField": ["x", "s"] if grouped and chart["type"] == "bar" else "x", "yField": "y"}
    if grouped:
        spec["seriesField"] = "s"
    return [{"tag": "chart", "aspect_ratio": "4:3" if len(points) > 8 else "16:9", "chart_spec": spec}]


def charts_as_text(text: str) -> str:
    """Router call: ``chart`` blocks as plain lines, for text messages."""

    def plain(m: re.Match) -> str:
        chart = parse_chart(m.group(1))
        lines = ["- " + ": ".join([" / ".join(r[:-1]), r[-1]] if len(r) > 1 else r) for r in chart["rows"]]
        return "\n".join(([f"{chart['title']}:"] if chart["title"] else []) + lines)

    return _CHART.sub(plain, text or "")


def _md_element(text: str) -> dict:
    return {"tag": "markdown", "content": text}


def _normalize_md(text: str) -> str:
    # Headings render inconsistently across Lark clients: make them bold.
    out = []
    for line in text.split("\n"):
        m = _HEADING.match(line)
        out.append(f"**{m.group(2).strip()}**" if m else line)
    return "\n".join(out)


def _chunks(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            parts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        parts.append(cur)
    return parts


def markdown_elements(text: str) -> list[dict]:
    """Router call: markdown -> card 2.0 elements (tables become tables,
    ``chart`` blocks become charts)."""
    parts = _CHART.split(text or "")  # text, chart body, text, …
    elements: list[dict] = []
    for i, part in enumerate(parts):
        elements += _chart_elements(part) if i % 2 else _text_elements(part)
    return elements


def _text_elements(text: str) -> list[dict]:
    lines = (text or "").split("\n")
    elements: list[dict] = []
    buf: list[str] = []
    i = 0

    def flush() -> None:
        block = "\n".join(buf).strip()
        buf.clear()
        if block:
            for part in _chunks(_normalize_md(block), MAX_MD_CHARS):
                elements.append(_md_element(part))

    while i < len(lines):
        line = lines[i]
        if (
            "|" in line
            and i + 1 < len(lines)
            and _TABLE_SEP.match(lines[i + 1])
            and len(_split_row(line)) >= 2
        ):
            flush()
            header = _split_row(line)
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            elements.append(_table_element(header, rows))
            if len(rows) > MAX_TABLE_ROWS:
                elements.append(_md_element(f"_… và {len(rows) - MAX_TABLE_ROWS} dòng nữa._"))
            continue
        buf.append(line)
        i += 1
    flush()
    return elements


# ---------------------------------------------------------------- cards


def card(elements: list[dict], header: str | None = None, template: str = "blue") -> dict:
    """Router call: a card 2.0 document (updatable, so taps can edit it)."""
    doc: dict = {
        "schema": "2.0",
        "config": {"update_multi": True, "width_mode": "fill"},
        "body": {"elements": elements or [_md_element(" ")]},
    }
    if header:
        doc["header"] = {"title": {"tag": "plain_text", "content": header[:100]}, "template": template}
    return doc


def button_row(buttons: list[tuple[str, dict]]) -> dict:
    """Router call: one row of buttons ``[(label, value), …]``; a value
    ``{"url": …}`` opens that link, any other value is a callback."""
    columns = []
    for idx, (label, value) in enumerate(buttons):
        style = "danger" if label.strip().lower().startswith(_DANGER) else ("primary" if idx == 0 else "default")
        behavior = (
            {"type": "open_url", "default_url": value["url"]}
            if set(value) == {"url"}
            else {"type": "callback", "value": value}
        )
        columns.append(
            {
                "tag": "column",
                "width": "auto",
                "elements": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": label},
                        "type": style,
                        "behaviors": [behavior],
                    }
                ],
            }
        )
    return {"tag": "column_set", "flex_mode": "flow", "horizontal_spacing": "small", "columns": columns}


def _size(doc: dict) -> int:
    return len(json.dumps(doc, ensure_ascii=False).encode("utf-8"))


def reply_cards(text: str, footer: list[dict] | None = None, header: str | None = None) -> list[dict]:
    """Router call: one reply -> 1..n cards; ``footer`` goes on the last."""
    elements = markdown_elements(text)
    cards: list[dict] = []
    cur: list[dict] = []
    for el in elements:
        full = el["tag"] in ("table", "chart") and sum(e["tag"] == el["tag"] for e in cur) >= MAX_PER_CARD
        if cur and (full or _size(card(cur + [el])) > MAX_CARD_BYTES):
            cards.append(card(cur))
            cur = []
        cur.append(el)
    if cur or not cards:
        cards.append(card(cur))
    if footer:
        last = cards[-1]["body"]["elements"]
        if _size(card(last + footer)) > MAX_CARD_BYTES:
            cards.append(card(list(footer)))
        else:
            last.extend(footer)
    if header:
        cards[0]["header"] = {"title": {"tag": "plain_text", "content": header[:100]}, "template": "blue"}
    return cards


def without_buttons(doc: dict, note: str) -> dict:
    """Router call: the same card with its button rows (and any older note) replaced by a note."""
    elements = [
        el
        for el in (doc.get("body") or {}).get("elements") or []
        if el.get("tag") not in ("column_set", "button", "action") and el.get("element_id") != "staff_note"
    ]
    elements.append(_md_element(note))
    new = dict(doc)
    new["body"] = {**(doc.get("body") or {}), "elements": elements}
    return new


def split_text(text: str, limit: int = 3800) -> list[str]:
    """Router call: plain-text fallback split (no silent truncation)."""
    return _chunks(text, limit) if text else []
