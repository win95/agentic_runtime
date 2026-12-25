# Skill maps

A skill map is a plan written in a skill's frontmatter: the steps, the tools each
step may use, and when to jump. The same map can be used in two ways:

| Mode | When | How strict |
|---|---|---|
| **Plan in the prompt** | Default, for any selected skill with a map | Advice. The agent may deviate if it says why |
| **Flow graph** | `harness.flow_subgraph.enabled: true` and a skill with a map | Enforced by code (`runtime/subgraph/flow.py`) |

No skill in `skills/` has a map today and no mission in `seeds/missions/` enables
the flow graph. Skills themselves are described in
[`skills/README.md`](../skills/README.md).

## Writing a map

```yaml
---
name: <skill-name>
description: What the skill is for.
keywords: word another
map:
  start: route
  reply_tools: [<reply_tool>]
  nodes:
    - id: route
      goal: Pick what the user needs.
      branches:
        - when: the user asks about something
          goto: look-up
        - when: the user wants to change something
          goto: prepare
    - id: look-up
      goal: Find the data and answer.
      tools: [<read_tool>]
      stop_when: the data does not exist; say so.
      terminal: true
    - id: prepare
      goal: Show what would change and ask for confirmation.
      tools: [<read_tool>]
      terminal: true
    - id: apply
      goal: Make the change the user confirmed.
      tools: [<read_tool>, <write_tool>]
      resume: true
      terminal: true
---
```

| Map key | Meaning |
|---|---|
| `nodes` | The steps, in order. Required |
| `start` | First node; defaults to the first in the list. In flow mode it is the router, not a step |
| `reply_tools` | Tools that send the answer to the user. When one succeeds in a flow that ends with a `terminal` node, the turn ends |
| `pipelines` | Writes that code performs after the user confirms a quote (`runtime/write_pipeline_runner.py`) |
| `route_history_tokens` | History shown to the flow router; default is what fits |
| `route_history_after_flow_tokens` | History shown when it routes again after a flow; default 0 |

| Node key | Meaning |
|---|---|
| `id` | Unique name. Required |
| `goal` | What the step achieves |
| `tools` | Tools it may use. Empty = the step only thinks. Built-ins such as `task` may be listed |
| `branches` | `when` (plain words, judged by the model) and `goto` (a node id). Without a branch, the next node in the list follows |
| `stop_when` | When to stop |
| `terminal` | Ends the flow |
| `resume` | Starts its own flow, which can only be entered when the session has earlier turns |
| `requires` | Tools that must have succeeded before this node's tools may run |
| `history_tokens` | History shown to the flow that starts at this node |

Token values are numbers or a share of the context window (`"3/32"`, `"30%"`).

Mistakes are logged, not fatal: an unknown tool, a `goto` to a missing node or a
duplicate id is dropped, and an unusable map is ignored while the skill still works.
Check the worker log after changing a map.

Keep the Markdown body short: when to use the skill and what not to do. The map is
the plan.

## Plan in the prompt

The maps of the selected skills are added to the system prompt as a short list of
steps. After the run, `plan_trace` in the result compares the tools that were called
with the map. It is computed from the calls, not from what the model says:

| Field | Meaning |
|---|---|
| `visited` | Nodes with a call to a tool that only they use |
| `tools_by_node` | Those calls, per node |
| `shared_tools` | Tools that several nodes list, so no single node is proven |
| `skipped` | Nodes not visited |
| `deviations` | Calls to tools that are in no node |

A one-line summary per skill goes into the execution notes.

## Flow graph

Only the map of the first selected skill that has one is compiled.

**Flows.** Each branch of the start node begins a flow, and so does each `resume`
node. A flow runs down the list until a `terminal` node or the next `resume` node.
Each flow is one agent with the tools of its own steps, so it cannot call a tool that
belongs to another flow.

**Routing.** A model call picks a flow by calling `select_flow`, or ends the turn
with `END` or `WAIT`. After a flow it may pick another one for the rest of the
request, but never the same flow twice in a turn. A missing or invalid choice is
retried up to `max_route_attempts`; after that the user is asked to clarify. The code
never guesses a flow. When the fast router already chose one, that choice is used for
the first step.

**Answer.** The user's answer is the last flow's reply text. Routing messages are
kept out of the flow agents and out of the answer.

**Limits.**

| Limit | Default | At the limit |
|---|---|---|
| `max_steps`: route calls plus flows in one run | 12 | The run ends with an error |
| `max_tool_calls_per_flow` | 10 | The flow stops with an error |
| The same tool with the same arguments, in one flow | 1 | Refused, whether the first call failed or succeeded |
| `requires` not met | | The call is refused and the missing tool is named |

The first two are set in the harness ([`agents-harness.md`](agents-harness.md)).

**Not supported in flow mode:** `execution.interrupt_on` and
`execution.response_format`. A mission that combines them fails with a clear error.

## Checking a change

Run `tests/test_skill_maps.py` (parsing), `tests/test_flow_router_structured.py` and
`tests/test_flow_harness_limits.py` (flow graph).
