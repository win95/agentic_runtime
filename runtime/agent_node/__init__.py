"""The Deep Agent node of the mission graph, split by step.

- ``node``: the orchestration (``deep_agent_node``).
- ``version``: the run's AgentVersion and its model config.
- ``tools``: MCP load + the permission-filtered tool list.
- ``mission_runtime_io``: the session's runtime row (todos, work state).
- ``context_blocks``: session history, long-term memory, work state.
- ``middleware``: the hook middleware and its flow copy.
- ``sandbox``: the session sandbox backend.
- ``worker``: the lazily built worker subagent.
- ``execute``: run as a flow subgraph or one free-form agent.
- ``result``: notes, result and persistence after the run.
- ``todo_approval``: Lark-card todo decisions (no agent run).
"""

from runtime.agent_node.node import deep_agent_node

__all__ = ["deep_agent_node"]
