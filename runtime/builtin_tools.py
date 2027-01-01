"""Names of the deepagents built-in tools (filesystem + ``task`` +"""

from __future__ import annotations

BUILTIN_TOOL_NAMES = frozenset({
    "ls", "read_file", "write_file", "edit_file", "delete",
    "glob", "grep", "task", "execute",
})
