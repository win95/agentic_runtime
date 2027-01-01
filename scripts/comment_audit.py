"""Audit Python docstrings/comments for one-line + single-call labeling."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DEFAULT_SCAN_ROOTS = [
    "app",
    "runtime",
    "services",
    "infra",
    "scripts",
    "seeds",
]

EXCLUDE_DIR_NAMES = {
    "manual",
    "tests",
    "__pycache__",
    ".archify",
    "alembic",
    "node_modules",
    ".venv",
}

CALL_PATTERNS = [
    re.compile(rf"\b{re.escape('NAME')}\s*\("),
    re.compile(rf"\.{re.escape('NAME')}\s*\("),
]


@dataclass
class SymbolDef:
    path: str
    lineno: int
    end_lineno: int
    kind: str
    name: str
    qualname: str
    docstring: str | None
    doc_lines: int
    pre_comment_lines: int
    is_framework_entry: bool = False


@dataclass
class CallSite:
    path: str
    lineno: int
    caller: str


@dataclass
class SymbolReport:
    path: str
    lineno: int
    kind: str
    name: str
    qualname: str
    call_count: int
    call_sites: list[CallSite] = field(default_factory=list)
    single_call: bool = False
    suggested_doc: str = ""
    doc_lines: int = 0
    pre_comment_lines: int = 0
    needs_shrink: bool = False
    skip_reason: str = ""


def iter_py_files(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                continue
            if "alembic" in path.parts and "versions" in path.parts:
                continue
            out.append(path)
    return sorted(out)


def _decorator_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for dec in getattr(node, "decorator_list", []) or []:
        if isinstance(dec, ast.Name):
            names.append(dec.id)
        elif isinstance(dec, ast.Attribute):
            names.append(dec.attr)
        elif isinstance(dec, ast.Call):
            fn = dec.func
            if isinstance(fn, ast.Attribute):
                names.append(fn.attr)
            elif isinstance(fn, ast.Name):
                names.append(fn.id)
    return names


def _is_framework_entry(node: ast.AST) -> bool:
    decs = _decorator_names(node)
    framework = {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "options",
        "task",
        "shared_task",
        "periodic_task",
        "app",
    }
    return bool(set(decs) & framework)


def _pre_def_comment_lines(lines: list[str], def_lineno: int) -> int:
    """Count consecutive # comment lines immediately above def (1-based lineno)."""
    idx = def_lineno - 2
    count = 0
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped:
            if count == 0:
                idx -= 1
                continue
            break
        if stripped.startswith("#"):
            count += 1
            idx -= 1
            continue
        break
    return count


def collect_symbols(path: Path) -> list[SymbolDef]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return []

    rel = path.relative_to(REPO).as_posix()
    symbols: list[SymbolDef] = []
    stack: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            qn = ".".join(stack + [node.name]) if stack else node.name
            doc = ast.get_docstring(node)
            symbols.append(
                SymbolDef(
                    path=rel,
                    lineno=node.lineno,
                    end_lineno=getattr(node, "end_lineno", node.lineno),
                    kind="class",
                    name=node.name,
                    qualname=qn,
                    docstring=doc,
                    doc_lines=len(doc.splitlines()) if doc else 0,
                    pre_comment_lines=_pre_def_comment_lines(lines, node.lineno),
                    is_framework_entry=False,
                )
            )
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def _visit_function(self, node: ast.AsyncFunctionDef | ast.FunctionDef) -> None:
            qn = ".".join(stack + [node.name]) if stack else node.name
            doc = ast.get_docstring(node)
            symbols.append(
                SymbolDef(
                    path=rel,
                    lineno=node.lineno,
                    end_lineno=getattr(node, "end_lineno", node.lineno),
                    kind="async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    name=node.name,
                    qualname=qn,
                    docstring=doc,
                    doc_lines=len(doc.splitlines()) if doc else 0,
                    pre_comment_lines=_pre_def_comment_lines(lines, node.lineno),
                    is_framework_entry=_is_framework_entry(node),
                )
            )

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_function(node)
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_function(node)
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

    Visitor().visit(tree)
    return symbols


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _build_caller_lookup(tree: ast.AST):
    spans: list[tuple[int, int, str]] = []

    class DefVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            spans.append((node.lineno, getattr(node, "end_lineno", node.lineno), node.name))
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            spans.append((node.lineno, getattr(node, "end_lineno", node.lineno), node.name))
            self.generic_visit(node)

    DefVisitor().visit(tree)

    def caller_at(lineno: int) -> str:
        best: str | None = None
        best_size = 10**9
        for start, end, name in spans:
            if start <= lineno <= end:
                size = end - start
                if size < best_size:
                    best_size = size
                    best = name
        return best or "<module>"

    return caller_at


def index_call_sites(files: list[Path]) -> dict[str, list[CallSite]]:
    index: dict[str, list[CallSite]] = defaultdict(list)
    for path in files:
        rel = path.relative_to(REPO).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            continue
        caller_at = _build_caller_lookup(tree)

        class CallVisitor(ast.NodeVisitor):
            def visit_Call(self, node: ast.Call) -> None:
                name = _call_name(node.func)
                if name:
                    index[name].append(
                        CallSite(
                            path=rel,
                            lineno=node.lineno,
                            caller=caller_at(node.lineno),
                        )
                    )
                self.generic_visit(node)

        CallVisitor().visit(tree)
    return index


def audit_files(files: list[Path]) -> list[SymbolReport]:
    all_symbols: list[SymbolDef] = []
    for path in files:
        all_symbols.extend(collect_symbols(path))

    by_name: dict[str, list[SymbolDef]] = defaultdict(list)
    for sym in all_symbols:
        by_name[sym.name].append(sym)

    call_index = index_call_sites(files)
    def_lines: dict[tuple[str, str], int] = {
        (sym.path, sym.name): sym.lineno for sym in all_symbols
    }

    reports: list[SymbolReport] = []
    for sym in all_symbols:
        skip = ""
        if sym.is_framework_entry:
            skip = "framework_entry"
        if sym.name == "main":
            skip = skip or "main"

        sites = list(call_index.get(sym.name, [])) if not skip else []
        sites = [s for s in sites if not (s.path == sym.path and s.lineno == sym.lineno)]

        ambiguous_name = len(by_name[sym.name]) > 1
        if ambiguous_name:
            skip = skip or "ambiguous_name"
            call_count = len(sites)
            single = False
        else:
            call_count = len(sites)
            single = call_count == 1 and not skip

        suggested = ""
        if single and sites:
            cs = sites[0]
            suggested = f"Gọi từ: {cs.path}::{cs.caller}"
        elif sym.is_framework_entry:
            suggested = "Gọi từ: framework (route/task entry)"

        needs = (sym.doc_lines > 1 or sym.pre_comment_lines > 1) and not skip

        reports.append(
            SymbolReport(
                path=sym.path,
                lineno=sym.lineno,
                kind=sym.kind,
                name=sym.name,
                qualname=sym.qualname,
                call_count=call_count,
                call_sites=sites[:20],
                single_call=single,
                suggested_doc=suggested,
                doc_lines=sym.doc_lines,
                pre_comment_lines=sym.pre_comment_lines,
                needs_shrink=needs,
                skip_reason=skip,
            )
        )
    return reports


def write_report(reports: list[SymbolReport], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    json_path = out_dir / f"comment-audit-{stamp}.json"
    md_path = out_dir / f"comment-audit-{stamp}.md"

    payload = [asdict(r) for r in reports]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    single = [r for r in reports if r.single_call]
    shrink = [r for r in reports if r.needs_shrink]
    lines = [
        f"# Comment audit {stamp}",
        "",
        f"- Symbols scanned: **{len(reports)}**",
        f"- Single-call: **{len(single)}**",
        f"- Needs shrink (>1 line doc/pre-comment): **{len(shrink)}**",
        "",
        "## Top files (needs_shrink)",
        "",
    ]
    per_file: dict[str, int] = defaultdict(int)
    for r in shrink:
        per_file[r.path] += 1
    for path, count in sorted(per_file.items(), key=lambda x: -x[1])[:30]:
        lines.append(f"- `{path}`: {count}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        nargs="*",
        default=DEFAULT_SCAN_ROOTS,
        help="Directories under repo root to scan",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "reports",
        help="Output directory for JSON/MD report",
    )
    args = parser.parse_args(argv)

    roots = [REPO / r for r in args.roots]
    files = iter_py_files(roots)
    reports = audit_files(files)
    json_path, md_path = write_report(reports, args.out)
    print(f"Wrote {json_path} ({len(reports)} symbols)")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())