"""MinIO upload tool (Layer 5) — for the agent_lark_worker agent."""

from __future__ import annotations

import posixpath

from langchain_core.tools import tool

from runtime.tools.registry import registry

# Same per-file cap as the sandbox export / artifact sink (256KB).
_MAX_FILE_BYTES = 256 * 1024
_MAX_ERROR_CHARS = 500


def _error(message: str) -> dict:
    return {"error": message, "stub": False}


def _validate_sandbox_path(path: str) -> str | None:
    """Return an error message when the sandbox path is unsafe, else None."""
    from runtime.sandbox.paths import resolve_output_upload_path

    _resolved, problem = resolve_output_upload_path(path)
    if problem:
        return f"minio_upload_file: {problem}"
    return None


def _output_listing(backend) -> str:
    """Files currently in the sandbox output dirs (for a not-found error)."""
    from runtime.sandbox.paths import output_listing_roots

    ls = getattr(backend, "ls", None)
    if ls is None:
        return "unknown (backend cannot list)"
    found: list[str] = []
    for root in output_listing_roots():
        try:
            listing = ls(root)
        except Exception:  # noqa: BLE001 — listing is best-effort
            continue
        entries = getattr(listing, "entries", None)
        if entries is None and isinstance(listing, list):
            entries = listing
        for entry in entries or []:
            if isinstance(entry, dict):
                if entry.get("is_dir"):
                    continue
                item = str(entry.get("path") or "")
            else:
                item = str(entry)
            if not item:
                continue
            if not item.startswith("/"):
                item = f"{root.rstrip('/')}/{item}"
            if item not in found:
                found.append(item)
    return ", ".join(found[:30]) if found else "(none)"


@tool
def minio_upload_file(path: str) -> dict:
    """Upload a file from the worker sandbox output dir to MinIO; returns its object key and URL.

    path: the file inside an output directory — ``output/<file>`` (preferred),
    ``/output/<file>`` or ``/tmp/output/<file>``. Other directories and ``..``
    are refused.
    """
    return _error("minio_upload_file: no sandbox backend bound for this run")


def bind_minio_upload_backend(
    tool,
    backend,
    *,
    agent_id: str,
    session_id: str | None,
    execution_id: str,
):
    """Bind a sandbox backend to a copy of ``minio_upload_file`` for one run."""
    def _bound(path: str) -> dict:
        try:
            from runtime.sandbox.paths import resolve_output_upload_path

            api_path, problem = resolve_output_upload_path(path)
            if problem:
                return _error(f"minio_upload_file: {problem}")
            from infra import minio_client
            from runtime.artifacts.sink import (
                artifact_object_key,
                content_type_for_name,
                resolve_file_basename,
            )

            basename = resolve_file_basename({"path": str(path).strip()})
            if not basename:
                return _error(
                    "minio_upload_file: could not resolve a safe file name "
                    f"from {path!r}"
                )
            download = getattr(backend, "download_files", None)
            if download is None:
                return _error(
                    "minio_upload_file: sandbox backend cannot download files"
                )
            try:
                responses = download([api_path])
            except Exception as exc:  # noqa: BLE001 — download failure is data
                return _error(
                    "minio_upload_file: could not download "
                    f"{path!r} ({str(exc)[:_MAX_ERROR_CHARS]}). Files currently "
                    f"in the output dirs: {_output_listing(backend)}"
                )
            if not responses:
                return _error(
                    f"minio_upload_file: could not download {path!r} "
                    "(empty response)"
                )
            resp = responses[0]
            if getattr(resp, "error", None):
                return _error(
                    "minio_upload_file: could not download "
                    f"{path!r} ({resp.error}). Files currently in the "
                    f"output dirs: {_output_listing(backend)}"
                )
            content = getattr(resp, "content", None)
            if content is None:
                body = b""
            elif isinstance(content, str):
                body = content.encode("utf-8")
            else:
                body = bytes(content)
            if not body:
                return _error(f"minio_upload_file: file is empty: {path!r}")
            if len(body) > _MAX_FILE_BYTES:
                return _error(
                    f"minio_upload_file: file is {len(body)} bytes, over the "
                    f"{_MAX_FILE_BYTES} byte cap: {path!r}"
                )
            key = artifact_object_key(
                agent_id=agent_id,
                session_id=session_id,
                execution_id=execution_id,
                basename=basename,
            )
            minio_client.upload_bytes(
                key, body, content_type=content_type_for_name(basename)
            )
            url = minio_client.presigned_get_url(key)
            return {
                "object_key": key,
                "url": url,
                "size": len(body),
                "filename": basename,
                "stub": False,
            }
        except Exception as exc:  # noqa: BLE001 — tool failures never raise
            return _error(
                "minio_upload_file: upload failed "
                f"({str(exc)[:_MAX_ERROR_CHARS]})"
            )

    return tool.model_copy(update={"func": _bound})


# Register under the minio capability — a WRITE tool (Layer 4): gated by
# allowed_tools, so only the worker (which lists it) may call it.
registry.register(minio_upload_file, capability="minio",
                  permission="minio:write", timeout_seconds=60, read_only=False)
