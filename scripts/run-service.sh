#!/usr/bin/env bash
# Run a repo service outside Docker with its env files loaded.
#
# Usage: scripts/run-service.sh <service> <command...>
#
#   scripts/run-service.sh api uvicorn app.main:app --host 0.0.0.0 --port 8000
#
# Loads the repo-root `.env` and then `.env.<service>` (per-service file
# wins on overlap) into the command's environment, WITHOUT overriding
# variables already exported in the shell. Precedence: real shell env >
# `.env.<service>` > `.env` — the same order pydantic-settings applies.
# A missing per-service file is a silent no-op: behaviour is then
# identical to running the command directly (only `.env` is loaded).
#
# Env files are resolved from the repo root (this script's parent dir),
# not from the caller's CWD, so the wrapper also works after a `cd`
# (e.g. `make migrate-users`). The command itself runs in the caller's
# CWD. Values are parsed by scripts/run_service_env.py with
# python-dotenv when available (handles quoted values and one-line JSON
# such as LARK_MCP_TOOL_CAPABILITIES); a stdlib fallback parser covers
# a Python without python-dotenv. The command's stdin is passed through
# untouched.
#
# Never put LARK_APP_SECRET (or any other secret value) in a per-service
# file: compose blanks it via the x-no-lark-app-secret anchors, and the
# same rule applies here — the secret travels via Docker secret /
# *_FILE, never as a plain env value.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <service> <command...>" >&2
  exit 2
fi

SERVICE="$1"
shift

# Service names become a filename (`.env.<service>`): reject anything
# that could escape the repo root or inject shell metacharacters.
if ! [[ "$SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || [[ "$SERVICE" == *..* ]]; then
  echo "run-service: invalid service name: $SERVICE" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Prefer the repo venv (it has python-dotenv per requirements.txt);
# fall back to any python3/python on PATH (the helper then uses its
# stdlib parser if dotenv is missing there).
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "run-service: no python found" >&2
  exit 2
fi

export RUN_SERVICE_ROOT="$ROOT"
exec "$PY" "$ROOT/scripts/run_service_env.py" "$SERVICE" "$@"
