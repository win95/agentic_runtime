# Session history in the prompt — what is sent, and why (2026-12-10)

MLflow traces of mission-runtime rounds and Lark chat turns showed the
session history at 37–53% of a round's input: one ~2–3k-token block,
sent 4–8 times per round, half of it redundant. The reductions:

| # | Change | Where | Scope |
|---|---|---|---|
| 1 | A route call after a flow ran re-sends no history: the routing and flow instructions it already used stay in `state["messages"]` as short stubs, and the new route instruction carries no history. The router still sees the flow's tool calls + reply. | `runtime/subgraph/flow.py` (`ROUTE_INSTRUCTION_STUB`, `flow_instruction_stub`, `route_history_after_flow_tokens`) | every flow-router agent; map key `route_history_after_flow_tokens` (default 0) restores a budget |
| 2 | A prior turn's `Input:` drops delivery plumbing (ids, `mission_runtime`, `router_flow`, nested `router_prior_turns`); a single remaining text field (`message`, `request`) is shown as plain text; an active round's input is omitted (runtime-generated). Group chats keep a `sender` hint. | `runtime/session_history.py` (`history_turn_input`, `render_turn`) | all agents |
| 3 | No long-term-memory retrieval for an active round (its input is the fixed round text, so retrieval only returned older copies of the same round). | `runtime/mission_graph.py` | `mode == active_round` only |
| 4 | The work-state "Kết quả lần trước" is dropped when it equals the last shown turn's Result **and** the turn is the same execution (an identical text from a different execution does not hide it); artifacts stay. | `runtime/mission_runtime.py` (`render_work_state_block`), `runtime/mission_graph.py` | all runs with a runtime work state |
| 5 | History caps use `estimate_text_tokens` (ASCII/3.3 + 2 per non-ASCII char; measured ~1.9 chars/token) instead of chars/4, so a 1,536-token slice is ~1,536 real tokens, not ~3,000. | `runtime/context_budget.py`, `cap_turns`, the history trimmer | history budgets only |
| 6 | History is trimmed by whole turns (oldest first, LTM before the newest turn), keeping the fence header and the work-state / base-config tail; no orphan `Result:` fragments. | `runtime/session_history.py` (`trim_history_block_to_token_budget`), `flow.py` | all flow-router agents |

`estimate_tokens` (chars/4) is unchanged for the router prompt, route
instruction, tool-result and other budgets: switching it globally made
the router-prompt size guard (`tests/test_router_prompt.py`) report 1,328
for the unchanged prompt and would squeeze the pre-router's catalog,
history and even the user message under `ROUTER_PROMPT_TOKENS=1024`.
Moving those budgets to real tokens needs a coordinated retune
(`ROUTER_PROMPT_TOKENS`, `ROUTE_INSTRUCTION_TOKENS` ~x1.7 and the guard).

Follow-up (review fixes, 2026-12-10): three history-adjacent
measurements that were still in estimate units moved to real tokens,
because the history trimmer already counts real tokens — the
route-instruction residual (`flow.py`: the non-history part, the
history-intro and the shrink-loop guard), the reserved-history
estimate in `runtime/agent_node/middleware.py`, and the router history slice in
`runtime/router/prompt.py` (now trimmed by whole turns, not by lines).
So `ROUTE_INSTRUCTION_TOKENS` and `ROUTER_HISTORY_TOKENS` now mean
real tokens where they bound a history slice; the slices are ~half the
chars they were. The route catalog budget and the router prompt's total
guard stay in estimate units.
