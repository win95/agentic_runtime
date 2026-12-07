"""Deep Agents backend backed by a self-hosted OpenSandbox sandbox."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileData,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    LsResult,
    ReadResult,
)
from deepagents.backends.sandbox import BaseSandbox, normalize_read_bounds

from runtime.sandbox.command_output import combine_stdout_stderr, split_command_streams
from runtime.sandbox.paths import (
    OUTPUT_REAL as OUTPUT_LIST_DIR,
)
from runtime.sandbox.paths import (
    WORKDIR,
    normalize_output_export_path,
    resolve_files_api_path,
)

logger = logging.getLogger(__name__)

MTIME_SKEW_TOLERANCE = timedelta(seconds=5)

# Idempotent layout: real /output; /workspace/output → symlink.
# If an older sandbox has a real /workspace/output directory, move files into /output first.
BOOTSTRAP_WORKSPACE_SHELL = (
    "mkdir -p /workspace /output && "
    "if [ -L /workspace/output ]; then :; "
    'elif [ -d /workspace/output ]; then '
    "shopt -s dotglob nullglob; "
    'files=(/workspace/output/*); '
    'if [ ${#files[@]} -gt 0 ]; then mv "${files[@]}" /output/; fi; '
    "rmdir /workspace/output 2>/dev/null || rm -rf /workspace/output; "
    "ln -sfn /output /workspace/output; "
    'elif [ -e /workspace/output ]; then rm -f /workspace/output; ln -sfn /output /workspace/output; '
    "else ln -sfn /output /workspace/output; fi"
)


def entry_modified_at_utc(mod: datetime) -> datetime:
    """Container ``modified_at``: naive values treated as UTC; aware → UTC."""
    if mod.tzinfo is None:
        return mod.replace(tzinfo=timezone.utc)
    return mod.astimezone(timezone.utc)

RecreateFn = Callable[[], tuple[Any, str] | None]


def is_sandbox_not_found(exc: BaseException) -> bool:
    text = str(exc).upper()
    return "SANDBOX_NOT_FOUND" in text or "DOCKER::SANDBOX_NOT_FOUND" in text


def is_transport_failure(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in {"RemoteProtocolError", "ReadError", "ConnectError", "ReadTimeout"}:
        return True
    mod = type(exc).__module__ or ""
    return "httpx" in mod or "httpcore" in mod


class OpenSandboxBackend(BaseSandbox):
    """``BaseSandbox`` over OpenSandbox 1.2+ files + commands APIs."""

    enable_capture_offload = True

    def __init__(
        self,
        sandbox,
        sandbox_id: str,
        *,
        command_timeout_seconds: int = 90,
        command_timeout_max_seconds: int = 600,
        recreate_callback: RecreateFn | None = None,
    ):
        self._sandbox = sandbox
        self._sandbox_id = sandbox_id
        self._default_timeout = max(1, int(command_timeout_seconds or 90))
        self._max_timeout = max(
            self._default_timeout, int(command_timeout_max_seconds or 600)
        )
        self._recreate_callback = recreate_callback
        self._unavailable = False
        self._recreate_attempted = False
        self._run_started_at: float | None = None
        self._clock_skew: float = 0.0

    @property
    def id(self) -> str:
        return self._sandbox_id

    def begin_run_export(self, host_started_at: float) -> None:
        """Record run start for mtime-based export (host monotonic clock)."""
        self._run_started_at = float(host_started_at)
        self._clock_skew = self._probe_clock_skew(host_started_at)

    def _probe_clock_skew(self, host_started_at: float) -> float:
        resp = self._run_command("date +%s", timeout_seconds=5, allow_recreate=False)
        if resp.exit_code != 0:
            return 0.0
        try:
            container = float((resp.output or "").strip().split()[0])
            return container - host_started_at
        except (ValueError, IndexError):
            return 0.0

    def _effective_timeout(self, timeout: int | None) -> int:
        if timeout is None:
            requested = self._default_timeout
        else:
            requested = int(timeout)
        return max(1, min(requested, self._max_timeout))

    def _mark_unavailable_after_failure(self, exc: BaseException) -> bool:
        """Whether this exception should permanently mark the backend unavailable."""
        if is_sandbox_not_found(exc):
            return self._recreate_attempted or self._recreate_callback is None
        if is_transport_failure(exc):
            return self._recreate_attempted
        return False

    def _run_command(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        allow_recreate: bool = True,
        working_directory: str | None = None,
    ) -> ExecuteResponse:
        if self._unavailable:
            return ExecuteResponse(
                output="Sandbox unavailable — session sandbox was removed or could not be recreated",
                exit_code=127,
                truncated=False,
            )
        from opensandbox.models.execd import RunCommandOpts

        effective = self._effective_timeout(timeout_seconds)
        opts = RunCommandOpts(
            timeout=timedelta(seconds=effective),
            working_directory=working_directory or WORKDIR,
        )
        try:
            execution = self._sandbox.commands.run(command, opts=opts)
        except Exception as exc:  # noqa: BLE001
            if allow_recreate and not self._recreate_attempted and is_sandbox_not_found(exc):
                if self._try_recreate():
                    return self._run_command(
                        command,
                        timeout_seconds=timeout_seconds,
                        allow_recreate=False,
                        working_directory=working_directory,
                    )
            if self._unavailable or (
                is_sandbox_not_found(exc) and self._recreate_attempted
            ):
                self._unavailable = True
                return ExecuteResponse(
                    output=(
                        "Sandbox unavailable — session sandbox was removed "
                        "or could not be recreated"
                    ),
                    exit_code=127,
                    truncated=False,
                )
            if self._mark_unavailable_after_failure(exc):
                self._unavailable = True
                return ExecuteResponse(
                    output=(
                        "Sandbox unavailable — session sandbox was removed "
                        "or could not be recreated"
                    ),
                    exit_code=127,
                    truncated=False,
                )
            if is_transport_failure(exc):
                logger.warning("Sandbox transport error on execute: %s", exc)
            return ExecuteResponse(
                output=f"Sandbox command failed: {exc}",
                exit_code=127,
                truncated=False,
            )

        stdout, stderr = split_command_streams(execution)
        exit_code = execution.exit_code
        if exit_code is None:
            msg = (
                f"command timed out after {effective}s; narrow the path or scope"
            )
            logger.info("Sandbox command timeout (exit_code=None): %s", command[:120])
            return ExecuteResponse(output=msg, exit_code=124, truncated=True)

        if not stdout and not stderr and execution.error:
            detail = str(execution.error)
            if "timeout" in detail.lower() or "timed out" in detail.lower():
                return ExecuteResponse(
                    output=(
                        f"command timed out after {effective}s; narrow the path or scope"
                    ),
                    exit_code=124,
                    truncated=True,
                )
            return ExecuteResponse(output=detail, exit_code=exit_code or 1, truncated=False)

        output = combine_stdout_stderr(stdout, stderr, int(exit_code or 0))
        if int(exit_code or 0) != 0 and not output.strip():
            output = f"command exited {exit_code}"
        return ExecuteResponse(
            output=output,
            exit_code=int(exit_code or 0),
            truncated=False,
        )

    def _try_recreate(self) -> bool:
        self._recreate_attempted = True
        if self._recreate_callback is None:
            self._unavailable = True
            return False
        try:
            result = self._recreate_callback()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sandbox recreate callback failed: %s", exc)
            self._unavailable = True
            return False
        if not result:
            self._unavailable = True
            return False
        handle, sandbox_id = result
        self._sandbox = handle
        self._sandbox_id = sandbox_id
        self._unavailable = False
        logger.info("Sandbox expired, recreated as %s", sandbox_id)
        bootstrap_sandbox_workspace(self)
        return True

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return self._run_command(command, timeout_seconds=timeout)

    def ls(self, path: str) -> LsResult:
        if self._unavailable:
            return LsResult(error="Sandbox unavailable")
        from opensandbox.models.filesystem import DirectoryListEntry

        api_path = resolve_files_api_path(path)
        try:
            entries = self._sandbox.files.list_directory(
                DirectoryListEntry(path=api_path, depth=1)
            )
        except Exception as exc:  # noqa: BLE001
            if not self._recreate_attempted and is_sandbox_not_found(exc):
                if self._try_recreate():
                    return self.ls(path)
            return LsResult(error=f"Path '{path}': {exc}")
        file_infos = []
        for entry in entries:
            entry_type = (getattr(entry, "entry_type", None) or "").lower()
            is_dir = entry_type in {"dir", "directory", "d"}
            if not is_dir and entry.size == 0 and entry_type not in {"file", "f", ""}:
                is_dir = entry_type == ""
            file_infos.append({"path": entry.path, "is_dir": is_dir})
        return LsResult(entries=file_infos)

    def read(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        if self._unavailable:
            return ReadResult(error=f"File '{file_path}': sandbox unavailable")
        offset, limit = normalize_read_bounds(offset, limit)
        if limit <= 0:
            return ReadResult(
                no_lines_requested=True,
                file_data=FileData(content="", encoding="utf-8"),
            )
        sdk_offset = offset + 1
        api_path = resolve_files_api_path(file_path)
        try:
            content = self._sandbox.files.read_file(
                api_path,
                offset=sdk_offset,
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001
            if not self._recreate_attempted and is_sandbox_not_found(exc):
                if self._try_recreate():
                    return self.read(file_path, offset=offset, limit=limit)
            return ReadResult(error=f"File '{file_path}': {exc}")
        if not content:
            return ReadResult(
                file_data=FileData(content="", encoding="utf-8"),
            )
        lines = content.split("\n")
        if content.endswith("\n") and lines:
            lines = lines[:-1]
        n = len(lines)
        start = offset + 1
        end = offset + n
        next_off = end if n >= limit else None
        total = end if next_off is None else None
        return ReadResult(
            file_data=FileData(content=content, encoding="utf-8"),
            start_line=start,
            end_line=end,
            next_offset=next_off,
            total_lines=total,
        )

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        if self._unavailable:
            return GlobResult(matches=None, error="Sandbox unavailable")
        from opensandbox.models.filesystem import SearchEntry

        search_path = resolve_files_api_path(path) if path else WORKDIR
        try:
            matches = self._sandbox.files.search(
                SearchEntry(path=search_path, pattern=pattern)
            )
        except Exception as exc:  # noqa: BLE001
            if not self._recreate_attempted and is_sandbox_not_found(exc):
                if self._try_recreate():
                    return self.glob(pattern, path=path)
            return GlobResult(matches=None, error=str(exc))
        return GlobResult(matches=[{"path": m.path, "is_dir": False} for m in matches])

    def list_output_files_for_export(
        self, run_started_at: float, clock_skew: float = 0.0
    ) -> tuple[list[dict], list[str]]:
        """Top-level output files with ``modified_at`` after run start (mtime filter)."""
        notes: list[str] = []
        cutoff = (
            datetime.fromtimestamp(
                float(run_started_at) + float(clock_skew), tz=timezone.utc
            )
            - MTIME_SKEW_TOLERANCE
        )
        by_path: dict[str, dict] = {}
        try:
            from opensandbox.models.filesystem import DirectoryListEntry

            entries = self._sandbox.files.list_directory(
                DirectoryListEntry(path=OUTPUT_LIST_DIR, depth=1)
            )
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Export: could not list '{OUTPUT_LIST_DIR}' ({exc})")
            entries = []
        for entry in entries:
            entry_type = (getattr(entry, "entry_type", None) or "").lower()
            if entry_type in {"dir", "directory", "d"}:
                continue
            path = entry.path
            norm = normalize_output_export_path(path)
            if norm is None:
                continue
            mod = entry.modified_at
            if not isinstance(mod, datetime):
                continue
            if entry_modified_at_utc(mod) < cutoff:
                continue
            if norm not in by_path:
                by_path[norm] = {
                    "path": norm,
                    "size": int(entry.size),
                    "modified_at": mod,
                }
        items = sorted(by_path.values(), key=lambda x: x["path"])
        if not items and not notes:
            notes.append(
                "Export: no report files newer than this run's start under output/"
            )
        return items, notes

    def has_exportable_files_since_run(
        self, run_started_at: float, clock_skew: float = 0.0
    ) -> tuple[bool | None, str | None]:
        try:
            items, notes = self.list_output_files_for_export(run_started_at, clock_skew)
            for note in notes:
                if "could not list" in note.lower():
                    return None, note
            import os

            from runtime.sandbox.export import REPORT_FILE_CONTENT_TYPES

            for item in items:
                ext = os.path.splitext(item["path"])[1].lower()
                if ext in REPORT_FILE_CONTENT_TYPES:
                    return True, None
            return False, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

    def upload_files(
        self, files: list[tuple[str, bytes]]
    ) -> list[FileUploadResponse]:
        from opensandbox.models.filesystem import WriteEntry

        if self._unavailable:
            return [
                FileUploadResponse(path=p, error="sandbox unavailable")
                for p, _ in files
            ]
        pairs = [(resolve_files_api_path(p), data) for p, data in files]
        try:
            self._sandbox.files.write_files(
                [WriteEntry(path=path, data=content) for path, content in pairs]
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sandbox upload failed: %s", exc)
            return [
                FileUploadResponse(path=path, error=str(exc)[:200])
                for path, _ in files
            ]
        return [FileUploadResponse(path=path) for path, _ in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        if self._unavailable:
            return [
                FileDownloadResponse(path=p, error="sandbox unavailable")
                for p in paths
            ]
        responses: list[FileDownloadResponse] = []
        for path in paths:
            api_path = resolve_files_api_path(path)
            try:
                content = self._sandbox.files.read_bytes(api_path)
            except Exception as exc:  # noqa: BLE001
                responses.append(
                    FileDownloadResponse(path=path, error=str(exc)[:200])
                )
            else:
                responses.append(FileDownloadResponse(path=path, content=content))
        return responses

    def write(self, file_path: str, content: str):
        from deepagents.backends.protocol import WriteResult

        resolved = resolve_files_api_path(file_path)
        preflight_error = self._write_preflight(resolved)
        if preflight_error is not None:
            return preflight_error
        responses = self.upload_files([(file_path, content.encode("utf-8"))])
        if not responses:
            raise AssertionError("upload_files returned no responses")
        response = responses[0]
        if response.error:
            return WriteResult(
                error=f"Failed to write file '{file_path}': {response.error}"
            )
        return WriteResult(path=file_path)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ):
        return super().edit(
            resolve_files_api_path(file_path),
            old_string,
            new_string,
            replace_all=replace_all,
        )

    def delete(self, file_path: str):
        return super().delete(resolve_files_api_path(file_path))

    # --- Async twins (Phase F, R3a) -----------------------------------
    # The ``opensandbox`` SDK exposes only the sync ``SandboxSync``
    # client (see ``runtime/sandbox/provider.py``) — there is no
    # async SDK and no httpx client of ours to swap in — so every
    # async twin runs the sync method off-loop via ``to_thread``.
    # That is the ceiling for this backend, same as Lark/MinIO.
    # The sync methods stay: deepagents' ``BaseSandbox`` protocol
    # calls them synchronously, and sync callers / tests use them.

    async def begin_run_export_async(self, host_started_at: float) -> None:
        """Async twin of :meth:`begin_run_export`."""
        await asyncio.to_thread(self.begin_run_export, host_started_at)

    async def execute_async(
        self, command: str, *, timeout: int | None = None
    ) -> ExecuteResponse:
        """Async twin of :meth:`execute`."""
        return await asyncio.to_thread(self.execute, command, timeout=timeout)

    async def ls_async(self, path: str) -> LsResult:
        """Async twin of :meth:`ls`."""
        return await asyncio.to_thread(self.ls, path)

    async def read_async(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        """Async twin of :meth:`read`."""
        return await asyncio.to_thread(self.read, file_path, offset, limit)

    async def glob_async(self, pattern: str, path: str | None = None) -> GlobResult:
        """Async twin of :meth:`glob`."""
        return await asyncio.to_thread(self.glob, pattern, path)

    async def list_output_files_for_export_async(
        self, run_started_at: float, clock_skew: float = 0.0
    ) -> tuple[list[dict], list[str]]:
        """Async twin of :meth:`list_output_files_for_export`."""
        return await asyncio.to_thread(
            self.list_output_files_for_export, run_started_at, clock_skew
        )

    async def has_exportable_files_since_run_async(
        self, run_started_at: float, clock_skew: float = 0.0
    ) -> tuple[bool | None, str | None]:
        """Async twin of :meth:`has_exportable_files_since_run`."""
        return await asyncio.to_thread(
            self.has_exportable_files_since_run, run_started_at, clock_skew
        )

    async def upload_files_async(
        self, files: list[tuple[str, bytes]]
    ) -> list[FileUploadResponse]:
        """Async twin of :meth:`upload_files`."""
        return await asyncio.to_thread(self.upload_files, files)

    async def download_files_async(
        self, paths: list[str]
    ) -> list[FileDownloadResponse]:
        """Async twin of :meth:`download_files`."""
        return await asyncio.to_thread(self.download_files, paths)

    async def write_async(self, file_path: str, content: str):
        """Async twin of :meth:`write`."""
        return await asyncio.to_thread(self.write, file_path, content)

    async def edit_async(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ):
        """Async twin of :meth:`edit`."""
        return await asyncio.to_thread(
            self.edit, file_path, old_string, new_string, replace_all
        )

    async def delete_async(self, file_path: str):
        """Async twin of :meth:`delete`."""
        return await asyncio.to_thread(self.delete, file_path)


def bootstrap_sandbox_workspace(backend: OpenSandboxBackend) -> None:
    """Ensure ``/output`` is a real dir; ``/workspace/output`` links there for relative paths."""
    from opensandbox.models.filesystem import WriteEntry

    try:
        backend._sandbox.files.create_directories(
            [WriteEntry(path=WORKDIR), WriteEntry(path=OUTPUT_LIST_DIR)]
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("Sandbox create_directories fallback to shell: %s", exc)
    resp = backend._run_command(
        BOOTSTRAP_WORKSPACE_SHELL,
        timeout_seconds=30,
        allow_recreate=False,
        working_directory="/",
    )
    if resp.exit_code != 0:
        logger.warning("Sandbox workspace bootstrap incomplete: %s", resp.output)


def format_command_output(execution) -> str:
    """Backward-compatible single-string output (used in tests)."""
    stdout, stderr = split_command_streams(execution)
    code = int(getattr(execution, "exit_code", 0) or 0)
    return combine_stdout_stderr(stdout, stderr, code)