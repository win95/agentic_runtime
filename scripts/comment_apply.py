"""Apply one-line docstring rules from comment_audit JSON (conservative)."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SECTION_BANNER = re.compile(r"^\s*#\s*---.+\s*$")
MODULE_ESSAY = re.compile(r'^("""|\'\'\')', re.MULTILINE)


def _first_line(text: str | None) -> str:
    if not text:
        return ""
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s.splitlines()[0] if "\n" in s else s
    return text.splitlines()[0].strip() if text else ""


def _shrink_module_docstring(text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    doc = ast.get_docstring(tree, clean=False)
    if not doc or len(doc.splitlines()) <= 1:
        return text
    first = _first_line(doc)
    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    start = 0
    if lines[0].strip().startswith(('"""', "'''")):
        quote = '"""' if '"""' in lines[0] else "'''"
        if lines[0].count(quote) >= 2 and lines[0].strip().endswith(quote):
            lines[0] = f'{quote}{first}{quote}\n'
            return "".join(lines)
        new: list[str] = [f'{quote}{first}{quote}\n']
        i = 1
        while i < len(lines):
            if quote in lines[i]:
                i += 1
                break
            i += 1
        return "".join(new + lines[i:])
    return text


def _replace_function_docstrings(text: str, updates: dict[tuple[int, str], str]) -> str:
    lines = text.splitlines(keepends=True)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text

    replacements: list[tuple[int, int | None, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        key = (node.lineno, node.name)
        doc = ast.get_docstring(node, clean=False)
        if not doc:
            continue
        if key in updates:
            new_doc = updates[key]
        elif len(doc.splitlines()) > 1:
            new_doc = _first_line(doc)
        else:
            continue
        body0 = node.body[0]
        if isinstance(body0, ast.Expr) and isinstance(body0.value, ast.Constant):
            if isinstance(body0.value.value, str):
                end_ln = getattr(body0, "end_lineno", body0.lineno)
                replacements.append((body0.lineno - 1, end_ln, new_doc))

    if not replacements:
        return text

    replacements.sort(key=lambda x: x[0], reverse=True)
    for start, end_ln, new_doc in replacements:
        quote = '"""'
        orig = lines[start]
        indent = orig[: len(orig) - len(orig.lstrip())]
        new_block = f"{indent}{quote}{new_doc}{quote}\n"
        if end_ln is not None:
            lines[start:end_ln] = [new_block]
        else:
            lines[start] = new_block

    return "".join(lines)


def apply_file(path: Path, symbol_updates: dict[tuple[int, str], str]) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if SECTION_BANNER.match(line):
            continue
        out_lines.append(line)
    text = "".join(out_lines)
    text = _shrink_module_docstring(text)
    return _replace_function_docstrings(text, symbol_updates)


def load_updates(report_path: Path, *, roots_prefix: tuple[str, ...]) -> dict[str, dict[tuple[int, str], str]]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    by_file: dict[str, dict[tuple[int, str], str]] = {}

    for row in data:
        path = row["path"]
        if roots_prefix and not path.startswith(roots_prefix):
            continue
        if row.get("skip_reason"):
            continue
        key = (row["lineno"], row["name"])
        if row.get("single_call") and row.get("suggested_doc"):
            by_file.setdefault(path, {})[key] = row["suggested_doc"]
    return by_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="comment-audit-*.json")
    parser.add_argument(
        "--prefix",
        action="append",
        default=[],
        help="Only apply files whose path starts with this prefix (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from scripts.comment_audit import DEFAULT_SCAN_ROOTS, iter_py_files

    prefixes = tuple(args.prefix) if args.prefix else tuple()
    by_file = load_updates(args.report, roots_prefix=prefixes)
    if prefixes:
        roots = [REPO / p for p in prefixes]
    else:
        roots = [REPO / r for r in DEFAULT_SCAN_ROOTS]
    files = iter_py_files(roots)
    changed = 0
    for path in files:
        rel = path.relative_to(REPO).as_posix()
        updates = by_file.get(rel, {})
        new_text = apply_file(path, updates)
        old_text = path.read_text(encoding="utf-8", errors="replace")
        if new_text != old_text and not args.dry_run:
            path.write_text(new_text, encoding="utf-8")
            changed += 1
    print(f"Updated {changed} files (prefixes={prefixes or 'all'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())