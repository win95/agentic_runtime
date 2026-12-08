"""Env-file loader for scripts/run-service.sh (do not call directly).

Merges the repo-root shared ``.env`` and the per-service ``.env.<service>``
into the child process environment, then execs the command.

Precedence (highest first): real shell environment > ``.env.<service>`` >
shared ``.env``. This matches pydantic-settings, which the app Settings
classes use (init args > real env > .env file > code default).

Missing files are a silent no-op, so behaviour is identical to today
when no per-service file exists yet. Values are parsed with
python-dotenv (handles quoted values and one-line JSON such as
LARK_MCP_TOOL_CAPABILITIES) when it is importable; otherwise a stdlib
fallback parser is used. No secret value is ever printed or hard-coded
here; LARK_APP_SECRET must stay out of the per-service files (compose
blanks it via the x-no-lark-app-secret anchors).
"""

import os
import sys

SERVICE = sys.argv[1]
COMMAND = sys.argv[2:]
ROOT = os.environ.pop("RUN_SERVICE_ROOT")
FORCE_FALLBACK = os.environ.pop("RUN_SERVICE_FORCE_FALLBACK", "") == "1"


def _unescape_double_quoted(value):
    """Decode backslash escapes the way dotenv does for "quoted" values."""
    bs = chr(92)
    placeholder = "\x00"
    return (
        value.replace(bs + bs, placeholder)
        .replace(bs + "n", "\n")
        .replace(bs + "r", "\r")
        .replace(bs + "t", "\t")
        .replace(bs + '"', '"')
        .replace(bs + "$", "$")
        .replace(placeholder, bs)
    )


def _stdlib_parse(path):
    """Minimal .env parser (fallback when python-dotenv is unavailable).

    Handles `export ` prefixes, single/double quotes, and unquoted values
    (including one-line JSON — the whole rest of the line is the value).
    """
    sq, dq = chr(39), chr(34)
    values = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in (sq, dq):
                inner = val[1:-1]
                val = _unescape_double_quoted(inner) if val[0] == dq else inner
            elif " #" in val:
                val = val.split(" #", 1)[0].rstrip()
            if key:
                values[key] = val
    return values


def _load(path):
    """Parse one env file; missing file -> {} (silent no-op)."""
    if not os.path.isfile(path):
        return {}
    if not FORCE_FALLBACK:
        try:
            from dotenv import dotenv_values

            return {k: v for k, v in dotenv_values(path).items() if v is not None}
        except ImportError:
            pass
    return _stdlib_parse(path)


def main():
    # Keys present before loading are real shell env and always win.
    real_env = set(os.environ)
    merged = {}
    merged.update(_load(os.path.join(ROOT, ".env")))
    merged.update(_load(os.path.join(ROOT, ".env." + SERVICE)))
    for key, value in merged.items():
        if key not in real_env:
            os.environ[key] = value
    try:
        os.execvp(COMMAND[0], COMMAND)
    except FileNotFoundError:
        print(f"run-service: command not found: {COMMAND[0]}", file=sys.stderr)
        sys.exit(127)


if __name__ == "__main__":
    main()
