"""Numbered web sources: what the web tools returned and how a text cites it.

Each page a search returns gets a number (:class:`SourceBook`) that the model
sees next to it and cites as ``[n]``. Afterwards the code drops numbers that
name no source, removes links the model had no business writing (page text is
written by strangers), renumbers, and writes the source list itself. So a
source shown to a person is always a page that was really found.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urldefrag, urlparse

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


@dataclass
class Source:
    ref: int
    url: str
    title: str = ""
    opened: bool = False


@dataclass
class SourceBook:
    """Every page the run's searches returned, numbered in order of arrival."""

    by_url: dict[str, Source] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @staticmethod
    def _key(url: str) -> str:
        return urldefrag(url)[0].rstrip("/")

    def knows(self, url: str) -> bool:
        return self._key(url) in self.by_url

    def ref(self, url: str, *, title: str = "", opened: bool = False) -> int:
        source = self.by_url.setdefault(
            self._key(url), Source(ref=len(self.by_url) + 1, url=url)
        )
        source.title = source.title or " ".join(title.split())[:200]
        source.opened = source.opened or opened
        return source.ref

    def get(self, ref: int) -> Source | None:
        return next((s for s in self.by_url.values() if s.ref == ref), None)


class WebTools(AgentMiddleware):
    """Number the pages the web tools return; open only pages a search returned."""

    def __init__(self, book: SourceBook) -> None:
        super().__init__()
        self.book = book

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] not in ("tavily_search", "tavily_extract"):
            return await handler(request)
        if call["name"] == "tavily_extract":
            args = call.get("args") or {}
            urls = args.get("urls")
            known = [u for u in urls if self.book.knows(str(u))] if isinstance(urls, list) else []
            if not known:
                return ToolMessage(
                    content="Not opened: only pages from tavily_search results can be opened.",
                    tool_call_id=call["id"],
                    status="error",
                )
            request = request.override(tool_call={**call, "args": {**args, "urls": known}})
        result = await handler(request)
        if not isinstance(result, ToolMessage) or not isinstance(result.content, str):
            return result
        try:
            data = json.loads(result.content)
        except ValueError:
            return result
        if not isinstance(data, dict):
            return result
        if data.get("error"):
            self.book.errors.append(str(data["error"])[:200])
        numbered = {
            key: [
                {
                    "ref": self.book.ref(
                        item["url"], title=item.get("title") or "", opened=key == "pages"
                    ),
                    **{k: v for k, v in item.items() if k != "score"},
                }
                for item in data.get(key) or []
                if isinstance(item, dict) and item.get("url") and item.get("content")
            ]
            for key in ("results", "pages")
            if key in data
        }
        return result.model_copy(
            update={"content": json.dumps({**data, **numbered}, ensure_ascii=False)}
        )


_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(
    r"\[(?P<text>[^\]]+)\]\(\s*<?(?P<target>(?:https?:)?//[^)\s>]*)[^)]*\)"
    r"|<?(?P<bare>https?://[^\s<>)\]|]+)>?"
)
_CITATION = re.compile(r"[ \t]*\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")
_FENCED = re.compile(r"(```.*?```)", re.DOTALL)


def cite(
    text: str, book: SourceBook, *, keep_link: Callable[[str], bool] = lambda url: False
) -> tuple[str, list[Source]]:
    """(text citing only real sources as [1], [2]…, those sources in order).

    Links are removed unless ``keep_link(url)``: a source is cited by number."""
    cited: list[Source] = []

    def _link(match: re.Match) -> str:
        url = match["target"] or match["bare"]
        if keep_link(url.rstrip(".,;:")):
            return match[0]
        label = (match["text"] or "").strip()
        # "[3](https://…)" is a citation written as a link: keep the number.
        return f"[{label}]" if label.isdigit() else label

    def _renumber(match: re.Match) -> str:
        out = ""
        for ref in re.findall(r"\d+", match.group(1)):
            source = book.get(int(ref))
            if source is None:
                continue
            if source not in cited:
                cited.append(source)
            mark = f"[{cited.index(source) + 1}]"
            if mark not in out:
                out += mark
        return f" {out}" if out and match.group(0)[0] in " \t" else out

    def _clean(part: str) -> str:
        return _CITATION.sub(_renumber, _LINK.sub(_link, _IMAGE.sub("", part)))

    parts = _FENCED.split(text)
    return "".join(p if p.startswith("```") else _clean(p) for p in parts).strip(), cited


def source_list(sources: list[Source]) -> str:
    """Numbered markdown links, in the order :func:`cite` numbered them."""
    lines = []
    for number, source in enumerate(sources, 1):
        title = re.sub(r"[\[\]\\`*<>|]", " ", source.title).strip() or urlparse(source.url).netloc
        # A markdown link target ends at the first space or ")".
        url = source.url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
        lines.append(f"{number}. [{title}]({url})")
    return "\n".join(lines)
