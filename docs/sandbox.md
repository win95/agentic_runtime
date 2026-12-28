# Sandbox backend — one OpenSandbox sandbox per session

By default the Deep Agent's file tools (`ls`, `read_file`, `write_file`,
`edit_file`, `delete`, `glob`, `grep`) run on deepagents' in-memory
`StateBackend`: files live only in the agent's LangGraph state and
there is no shell (`execute` is not offered). This page documents the
opt-in alternative: a self-hosted OpenSandbox sandbox per session,
so the agent can write and run real analysis code in an isolated
container.

It is off by default (`SANDBOX_ENABLED=false`), and both seeded missions set
`execution.sandbox: false`. `POST /chat` never uses it.

## When a sandbox is used

All three must hold, otherwise the run uses the in-memory backend:

1. `SANDBOX_ENABLED=true` in `.env` (master switch),
   plus `SANDBOX_API_KEY` set (the server refuses to start without
   one, so an empty key means "no server to talk to").
2. The mission opts in: `execution.sandbox: true` in its YAML (or a
   declared subagent with `sandbox: true`).
3. The execution has a `session_id`.

Session-less runs never get a sandbox. A sandbox failure (server down, dead sandbox,
create failure) never fails a run: the node falls back to the
in-memory backend and writes a note on the execution
(`Sandbox unavailable — in-memory file backend`); a working sandbox
is noted as `Sandbox backend: <sandbox_id>`.

## What runs where

- **Inside the sandbox:** only the Deep Agent's filesystem tools and
  `execute` — the agent writes analysis scripts and report files
  there and runs them.
- **Host-side:** every other tool (built-in and MCP) stays in the tool
  registry. The sandbox never receives credentials, API keys, or database
  access; the agent works from data the host-side tools already fetched.
  Network egress is whatever the server allows by default: the platform
  sets no egress policy.

The sandbox image MUST contain python3: deepagents' own file helpers
(`read`, `grep`, `glob`) run a small Python script inside the
sandbox. Default image is `python:3.12-slim`
(`SANDBOX_IMAGE`).

## Export — direct return in the execution result

A sandbox is ephemeral:
the reap destroys it without downloading files first, so a report
that only exists in the sandbox is lost. Missions that declare
`files` in their output schema get their files exported at the end
of every run, inline in the execution result:

- The agent writes report files under the real directory `/output`
  (also reachable as `output/` from cwd `/workspace` via
  `/workspace/output` → `/output`). Files elsewhere are not
  exported.
- Only files whose container ``modified_at`` is after this run's start
  time are exported (run start is recorded in Python; container clock
  skew is corrected once per run via ``date +%s`` with a 5s tolerance).
  ``modified_at`` from the Files API is compared in UTC (naive timestamps
  are treated as UTC).
  Stale files from earlier turns in the same session are skipped.
- `runtime/sandbox/export.py::export_output_files` lists `/output` via
  the OpenSandbox Files API (`list_directory`, depth 1), uses
  ``EntryInfo.size`` for caps, then fetches (`read_bytes` /
  `backend.download_files`)
  and inlines them into `result["files"]` as
  `{name, path, content_type, content}` with content decoded as
  UTF-8 text. The user gets them through the existing
  `GET /executions/{id}/result` API (`output.files[]`).
- Only text report formats: `.html`, `.csv`, `.md`, `.txt`, `.json`.
  Per-file cap 256 KiB, total cap 1 MiB — a report bigger than that
  does not belong inlined in a JSON result row. Skipped files are
  named in the execution notes, never silently dropped.
- The export never breaks a run: any failure yields `files: []`
  plus a note. A run that fell back to the in-memory backend
  exports nothing (`files: []` + the "Sandbox unavailable" note) —
  the StateBackend's files are not reachable from the node.
- Any mission can opt in by declaring `files` in its output schema +
  telling its agent to write into `output/`. With
  `output_files.required: true` in its harness, an agent that stops
  without writing a file is asked to do so.
- `output_artifacts.sink: minio` in the harness uploads the exported files
  to MinIO as well; `strip_inline` (default true) then drops the inline
  content.

## Lifecycle

- **Create:** the first opted-in execution of a session creates one
  sandbox (`SandboxSync.create` with ``timeout=SANDBOX_IDLE_TTL_SECONDS``) and
  stores the mapping in Postgres (`session_sandboxes`: `session_id` ->
  `sandbox_id`, plus agent / mission / image / `last_used_at`).
- **Reuse:** later executions re-attach (`SandboxSync.connect`) and call
  ``renew(timeout)`` so idle TTL matches settings. If the sandbox is gone
  (`SANDBOX_NOT_FOUND`), a fresh one is created and the row is rewritten.
- **Command timeout:** harness ``sandbox.command_timeout_seconds`` (default
  90) caps every ``execute`` / ``grep`` call; a timeout supplied by the model
  cannot exceed ``command_timeout_max_seconds`` (default 600) or the
  sandbox's remaining lifetime.
- **Reap:** Celery beat runs `app.worker.tasks.reap_idle_sandboxes`
  every `SANDBOX_IDLE_TTL_SECONDS` (default 3600). It destroys
  sandboxes idle longer than the TTL and marks their rows
  `destroyed`; a failed destroy stays `active` for the next reap.
- **Files are ephemeral past the TTL.** Anything the agent must keep
  beyond the session belongs in the execution result (summary /
  evidence) or the host-side report store — not in the sandbox.

## Setup

1. Start the OpenSandbox server (Docker first). Create the config once:
   `uvx opensandbox-server init-config ~/.sandbox.toml --example docker`
   (set `api_key`; `[docker] network_mode = "bridge"`). Then run the
   server as the `opensandbox-server` compose service:
   `docker compose up -d --build opensandbox-server` (publishes
   :8080, API key required; image pinned to `opensandbox-server==1.2.1`
   in `services/opensandbox/requirements.txt`). It mounts `~/.sandbox.toml`
   read-only (override the path with `OPENSANDBOX_CONFIG_FILE`) and the
   host Docker socket, and `services/opensandbox/entrypoint.py` applies
   the container-only overrides (`docker.host_ip`,
   `proxy.resolve_internal=false`, `store.path`) to a temp copy — the
   file itself is never edited. Running it on the host instead
   (`uvx opensandbox-server`) still works; stop the container first
   (same port).
2. `pip install -r requirements.txt` (includes the `opensandbox` SDK).
3. `make migrate` (table `session_sandboxes`).
4. Seed a mission whose YAML sets `execution.sandbox: true` (`make seed-agent AGENT=... MISSION=...`).
5. In `.env`: `SANDBOX_ENABLED=true`,
   `SANDBOX_API_KEY=<the server key>` (secret — `.env` only, never
   in chat or the repo), `SANDBOX_DOMAIN=localhost:8080` (or the
   server's address). If the server runs in Docker and the worker on
   the host, set `SANDBOX_USE_SERVER_PROXY=true`.
6. **Dockerized worker:** nothing more to set. Compose points api / worker /
   beat at `SANDBOX_DOMAIN=opensandbox-server:8080` with
   `SANDBOX_USE_SERVER_PROXY=true` (the server sits in another network
   than the sandboxes, so the SDK must go through its proxy); `.env`
   keeps the values for a worker on the host.
7. Restart the worker (and beat, for the reap task).

Check the server alone, without an agent:
`.venv/bin/python scripts/manual/probe_sandbox.py` (create, ls, execute).

Check a run: `GET /executions/{id}/result` →
`output["notes"]` — a sandbox run shows `Sandbox backend: <id>`;
with the server down the same run still succeeds with the
`Sandbox unavailable` note. The same notes are also in the run's
Markdown report (`output.report_markdown`, or the MinIO file at
`output.report_location`), section "Notes". There is no `notes`
column on `executions` — check `session_sandboxes` for the session
to confirm a sandbox was ever created.

## Code map

- `runtime/sandbox/opensandbox_backend.py` — `OpenSandboxBackend`
  (`BaseSandbox` subclass: `execute` / `upload_files` /
  `download_files` / `id`; everything else is `BaseSandbox` on top
  of `execute`). The `opensandbox` import is lazy, so the module
  imports without the SDK.
- `runtime/sandbox/provider.py` — the only place that touches the
  SDK (`create` / `connect` / `destroy` + `ConnectionConfigSync`);
  `OpenSandboxClient` is the injectable seam for tests.
- `app/services/sandbox_service.py` — resolve / destroy / reap over
  the `session_sandboxes` rows.
- `infra/models/` (`SessionSandbox`) + the `session_sandboxes` migration.
- `runtime/agent_node/` (`deep_agent_node`, `sandbox.py`) — resolves the
  backend per run and passes it to `build_deep_agent(backend=...)`;
  `runtime/deep_agent.py` — `backend=None` means the default
  `StateBackend`.
- `app/worker/tasks.py` + `app/worker/celery_app.py` — the reap beat
  task.

## Limits

- Only text files in `output/` within the size caps are kept. Everything
  else in the sandbox is lost at the reap.
- No egress policy per sandbox: it gets the server default. Credential
  Vault is not used; the sandbox gets no credentials at all.
- Default Docker deployment is plain-container isolation
  (gVisor/Kata/Firecracker are opt-in server config, not default).
- The server container runs with the host Docker socket, so whoever reaches
  it with the API key controls Docker on the host. Compose publishes port 8080
  on 127.0.0.1; `STORE_BIND_HOST` opens it (together with the stores).
- Tests (`tests/test_sandbox_wiring.py`, `tests/test_stop_output_files.py`)
  use a fake SDK; there is no automated test against a real server.
