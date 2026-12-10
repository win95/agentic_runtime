"""Auto-upload of a worker run's output files to MinIO (tran 2026-12-10).

A worker that ran out of budget (or simply forgot) left its file in the
sandbox: the caller then had nothing to link, and the user got "no
file". When a worker run ends — normally or on the budget stop — the
caller's `task` call goes through ``WorkerAutoUploader.upload_new``:
every file in the worker's output dirs that this run wrote and the
worker did not already upload is uploaded with the same bound
``minio_upload_file`` tool (same path rules, same key convention, same
size cap), and the links are added to the worker's result and to the
run's ``worker_files``.

Generic: any file type; only scratch names are skipped (hidden, *.tmp, *~).
Safeguards: only files written since the run started (``/output``, by
modification time) or not present when the worker was built
(``/tmp/output``); at most ``MAX_AUTO_UPLOADS`` per run; files over the
upload size cap are skipped and reported; a file is never uploaded
twice (by path+size, or by the file name+size a worker upload already
used); a transient failure is retried on the next `task` call instead
of dropping the file; every failure is logged and returned, never raised.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

MAX_AUTO_UPLOADS = 10


def _is_scratch_name(path: str) -> bool:
    """Scratch files the auto-upload must never send (hidden, temp, backup)."""
    name = path.rsplit("/", 1)[-1]
    return name.startswith(".") or name.endswith(".tmp") or name.endswith("~")


def _entry_paths(listing) -> list[str]:
    """File paths of an ``ls`` result (dict entries or plain strings)."""
    entries = getattr(listing, "entries", None)
    if entries is None and isinstance(listing, list):
        entries = listing
    paths: list[str] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            if entry.get("is_dir"):
                continue
            path = str(entry.get("path") or "")
        else:
            path = str(entry)
        if path:
            paths.append(path)
    return paths


class WorkerAutoUploader:
    def __init__(
        self,
        upload_tool,
        backend,
        *,
        run_started_at: float | None,
        meter,
        max_files: int = MAX_AUTO_UPLOADS,
        max_bytes: int | None = None,
    ):
        from runtime.sandbox.paths import TMP_OUTPUT
        from runtime.tools.minio_tools import _MAX_FILE_BYTES

        self._tool = upload_tool
        self._backend = backend
        self._started_at = run_started_at
        self._meter = meter
        self._max_files = max_files
        self._max_bytes = max_bytes if max_bytes is not None else _MAX_FILE_BYTES
        self._tmp_root = TMP_OUTPUT
        self._lock = threading.Lock()
        # (path, size) pairs already uploaded or permanently skipped.
        self._attempted: set[tuple[str, int | None]] = set()
        self._uploaded = 0
        # /tmp/output has no modification time in a listing: files
        # already there when the worker was built belong to earlier runs.
        self._baseline = set(self._list_tmp())

    def _list_tmp(self) -> list[str]:
        ls = getattr(self._backend, "ls", None)
        if ls is None:
            return []
        try:
            return _entry_paths(ls(self._tmp_root))
        except Exception:  # noqa: BLE001 — listing is best-effort
            return []

    def _candidates(self) -> tuple[list[tuple[str, int | None]], list[str]]:
        found: list[tuple[str, int | None]] = []
        errors: list[str] = []
        lister = getattr(self._backend, "list_output_files_for_export", None)
        if lister is not None and self._started_at is not None:
            try:
                items, _notes = lister(self._started_at)
            except Exception as exc:  # noqa: BLE001 — listing never breaks a run
                errors.append(f"could not list /output: {str(exc)[:160]}")
                items = []
            for item in items or []:
                path = str(item.get("path") or "")
                if path:
                    found.append((path, item.get("size")))
        for path in self._list_tmp():
            if path not in self._baseline:
                found.append((path, None))
        # Scratch is filtered here, before the cap loop in upload_new,
        # so it never consumes one of the MAX_AUTO_UPLOADS slots.
        return [(p, s) for p, s in found if not _is_scratch_name(p)], errors

    def _known_names(self) -> dict[str, int | None]:
        """Filenames the worker already uploaded, with their sizes."""
        known: dict[str, int | None] = {}
        for item in getattr(self._meter, "worker_uploaded_files", None) or []:
            if isinstance(item, dict) and item.get("filename"):
                known[str(item["filename"])] = item.get("size")
        return known

    def upload_new(self) -> tuple[list[dict], list[str]]:
        """Upload the run's not-yet-uploaded output files.

        Returns (new uploads as worker file dicts, error strings).
        """
        uploads: list[dict] = []
        with self._lock:
            candidates, errors = self._candidates()
            names = self._known_names()
            for path, size in candidates:
                name = path.rsplit("/", 1)[-1]
                # Same path+size was already uploaded or permanently
                # skipped; a rewritten file has a different size.
                if (path, size) in self._attempted:
                    continue
                known_size = names.get(name)
                if name in names and (known_size is None or size is None or known_size == size):
                    continue
                if self._uploaded >= self._max_files:
                    self._attempted.add((path, size))
                    errors.append(f"{path}: skipped, over {self._max_files} auto-uploads")
                    continue
                if size is not None and int(size) > self._max_bytes:
                    self._attempted.add((path, size))
                    errors.append(f"{path}: skipped, {size} bytes is over the {self._max_bytes} byte cap")
                    continue
                try:
                    result = self._tool.invoke({"path": path})
                except Exception as exc:  # noqa: BLE001 — failure is data
                    result = {"error": str(exc)[:200]}
                if not isinstance(result, dict) or result.get("error") or not result.get("object_key"):
                    # Transient: not marked attempted, so the next
                    # task call retries it instead of dropping the file.
                    errors.append(f"{path}: {str((result or {}).get('error') if isinstance(result, dict) else result)[:200]}")
                    continue
                self._attempted.add((path, size))
                self._uploaded += 1
                names[name] = result.get("size")
                entry = {
                    "minio_key": result.get("object_key"),
                    "filename": result.get("filename") or name,
                    "size": result.get("size"),
                    "url": result.get("url"),
                    "auto_uploaded": True,
                }
                uploads.append(entry)
                try:
                    self._meter.worker_uploaded_files.append(dict(entry))
                except Exception:  # noqa: BLE001 — a meter double without the list
                    pass
        for err in errors:
            logger.warning("Worker auto-upload: %s", err)
        if uploads:
            logger.info(
                "Worker auto-upload: %d file(s) uploaded (%s)",
                len(uploads),
                ", ".join(u["filename"] for u in uploads),
            )
        try:
            self._meter.worker_auto_upload_errors.extend(errors)
        except Exception:  # noqa: BLE001
            pass
        return uploads, errors


def merge_into_task_output(content, uploads: list[dict], errors: list[str]):
    """The worker's result with auto-uploaded files merged in.

    Returns the new content string, or None when there is nothing to
    merge or the content is not the worker's JSON object (a dict, or a
    JSON string of one) — plain text is left untouched.
    """
    import json

    if not uploads and not errors:
        return None
    if isinstance(content, dict):
        data = dict(content)
    elif isinstance(content, str):
        try:
            data = json.loads(content)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return None
    else:
        return None
    files = [f for f in (data.get("files") or []) if isinstance(f, dict)]
    have = {str(f.get("filename") or "") for f in files}
    files.extend(u for u in uploads if u["filename"] not in have)
    data["files"] = files
    if uploads:
        data["auto_uploaded_note"] = (
            "Runtime uploaded these output file(s) the worker had not "
            "uploaded: " + ", ".join(u["filename"] for u in uploads)
        )
    if errors:
        data["auto_upload_errors"] = errors
    return json.dumps(data, ensure_ascii=False)
