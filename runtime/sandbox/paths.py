"""Resolve agent-facing sandbox paths to OpenSandbox Files API paths."""

from __future__ import annotations

WORKDIR = "/workspace"
OUTPUT_REAL = "/output"
WORKSPACE_OUTPUT = f"{WORKDIR}/output"


def _collapse_slashes(path: str) -> str:
    while "//" in path:
        path = path.replace("//", "/")
    return path


def resolve_files_api_path(path: str, *, cwd: str = WORKDIR) -> str:
    """Map cwd-relative and ``/workspace/output`` aliases to real API paths."""
    raw = (path or "").strip()
    if not raw or raw == ".":
        return cwd
    if raw.startswith("/"):
        abs_path = _collapse_slashes(raw)
    else:
        base = cwd.rstrip("/")
        abs_path = _collapse_slashes(f"{base}/{raw}")
    if abs_path == WORKSPACE_OUTPUT or abs_path.startswith(f"{WORKSPACE_OUTPUT}/"):
        suffix = abs_path[len(WORKSPACE_OUTPUT) :]
        return f"{OUTPUT_REAL}{suffix}" if suffix else OUTPUT_REAL
    return abs_path


def normalize_output_export_path(path: str) -> str | None:
    """Gọi từ: runtime/sandbox/opensandbox_backend.py::list_output_files_for_export"""
    canonical = resolve_files_api_path(path)
    parts = canonical.strip("/").split("/")
    if len(parts) == 2 and parts[0] == "output":
        return f"/{parts[0]}/{parts[1]}"
    return None

# Output roots a worker may upload from (minio_upload_file). The agent
# may name a file as ``output/x``, ``/output/x``, ``/workspace/output/x``
# or ``/tmp/output/x`` (or a bare ``x`` = ``output/x``); anything else —
# another directory, or any ``..`` segment — is refused.
TMP_OUTPUT = "/tmp/output"
OUTPUT_UPLOAD_ROOTS = (OUTPUT_REAL, WORKSPACE_OUTPUT, TMP_OUTPUT)


def resolve_output_upload_path(path: str) -> tuple[str | None, str | None]:
    """Map an upload path to a Files-API path under an allowed output root."""
    raw = str(path or "").strip().replace("\\", "/")
    if not raw:
        return None, "path must not be empty"
    if ".." in raw.split("/"):
        return None, f"path traversal is not allowed: {path!r}"
    roots = ", ".join(["output/<file>", *(f"{r}/<file>" for r in OUTPUT_UPLOAD_ROOTS)])
    if raw.startswith("/"):
        abs_path = _collapse_slashes(raw)
    else:
        rel = raw[2:] if raw.startswith("./") else raw
        if "/" not in rel:
            rel = f"output/{rel}"
        if not rel.startswith("output/"):
            return None, (
                f"{path!r} is outside the output directories; allowed: {roots}"
            )
        abs_path = _collapse_slashes(f"{WORKDIR}/{rel}")
    for root in OUTPUT_UPLOAD_ROOTS:
        if abs_path.startswith(f"{root}/") and abs_path[len(root) + 1 :].strip("/"):
            return resolve_files_api_path(abs_path), None
    return None, f"{path!r} is outside the output directories; allowed: {roots}"


def output_listing_roots() -> tuple[str, ...]:
    """Real directories to list when an upload path is not found."""
    return (OUTPUT_REAL, TMP_OUTPUT)
