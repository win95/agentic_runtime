"""Names of the deepagents built-in tools (filesystem + ``task`` +
``execute``), in one light module so the skill-map parser and the deep
agent builder share them without an import cycle.

They come from deepagents middleware, not from the tool registry: a
skill map may still list one on a node (``tools: [task, ...]``) to make
it available in that flow when the run's agent class hides it by
default — see ``runtime/subgraph/flow.py::flow_builtin_exclusion``.
"""

from __future__ import annotations

BUILTIN_TOOL_NAMES = frozenset({
    "ls", "read_file", "write_file", "edit_file", "delete",
    "glob", "grep", "task", "execute",
})
