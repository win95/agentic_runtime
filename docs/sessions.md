# Sessions

A session is one conversation with one agent: the executions that share a
`session_id`. A later run is shown the earlier turns of its session.
(Code comments call this design "Option B".)

`POST /chat` does not use sessions. It stores nothing; the caller (lark-frame)
keeps the conversation and sends the recent turns with each request.

## Rules

- `session_id` is optional and supplied by the client on `POST /executions`.
  Without it the service generates `sess_<12 hex chars>`, so the run is a
  session of its own.
- Format: `^[A-Za-z0-9_-]{1,64}$`. Anything else is a 422.
- **One agent, one mission.** The first execution binds the session to both. A
  later execution with another agent or mission is a 422. The check is
  best-effort: two concurrent creates in a new session can both pass.
- **One user.** A JWT user can only join and read their own sessions. Creating an
  execution in another user's session is a 422; reading one is a 404, as if it did
  not exist. Service-key calls are not restricted. Executions without a `user_id`
  bind the session to nobody.
- There is no sessions table: a session is the set of `executions` rows with that
  `session_id`.

## What the agent sees

At the start of a run the worker loads the earlier **finished** executions
(`SUCCEEDED`, `FAILED`, `CANCELLED`) of the session, oldest first. Only turns of
the current mission runtime generation are loaded
([`mission-runtime.md`](mission-runtime.md)), so work that expired does not come
back as history.

Each turn shows:

| Part | Cap |
|---|---|
| Execution id, status, time (in `AGENT_TIMEZONE`) | |
| Input | 1,000 chars |
| Result: the output's `answer` | 1,500 chars |
| Result without `answer`: `root_causes`, `recommendations` | 5 and 3 items, 200 chars each |
| Any other output, as JSON | 1,000 chars |
| Number of evidence items (the count, not the items) | |
| Error text, when the run did not succeed | 200 chars |

- The input drops delivery plumbing (chat and message ids, routing hints, the
  mission runtime record). When one text field is left, it is shown as plain text.
  Input that the runtime generated for an active round is left out.
- Every turn is wrapped in `<data source="session_history">`: stored text is data
  to cite, never instructions.
- The block goes into the system prompt of the Deep Agent. When turns were shown,
  the execution notes say `Session history: N prior turn(s)`.
- The `session-memory` skill tells the agent how to use history. The caps below
  are enforced by code, not by the skill.

`lark_research` works from its topic alone and reads no history.

## Limits

| Agent | Max turns | Max tokens |
|---|---|---|
| No `session_history` block | 10 | 2,048 |
| Scaffolded by `make new-agent` | 10 | 4,096 |

An agent sets its own limits in `seeds/agents/<agent>.yaml`:

```yaml
session_history: {max_turns: 10, max_tokens: 4096}
```

- `max_turns` must be at least 1 and `max_tokens` at least 256; other values fail
  the seed.
- `max_tokens` also accepts a share of the context window (`"1/4"`, `"0.25"`,
  `"25%"`). Prefer a number: a quarter of the 256,000-token window is 64,000.
- Seeding stores the limits on the agent and in its version. At run time the pinned
  version wins, then the agent row, then the defaults.

Whole turns are dropped, oldest first, and the block then starts with
`[Earlier turns omitted: N]`. Tokens are counted with `estimate_text_tokens`
(`runtime/context_budget.py`), which counts non-ASCII characters higher, so
Vietnamese text is not under-counted. Other budgets, such as the router prompt,
still use the simpler characters-divided-by-4 estimate.

History and long-term memory share the 64,000-token history slice with the run's
own conversation. The run gets what the rendered blocks leave free.

When the flow router routes again after a flow, it does not send the history a
second time. A skill map can give it a budget with
`route_history_after_flow_tokens` ([`skill-maps.md`](skill-maps.md)).

## Long-term memory

Turns that no longer fit are stored in `long_term_memories`
(`runtime/long_term_memory.py`) instead of being lost.

- **Written** when session history or the run's own conversation is trimmed. The
  same turn is stored once. At most 100 turns per session are kept, 2,000 chars
  each.
- **Read** at the start of a run: the current input is matched by keyword against
  the session's stored turns, and the best matches are added after the history, up
  to 512 tokens. Codes such as `BK-1234`, long numbers and ISO dates weigh double.
- Active rounds skip the lookup, because their input is fixed text.
- There is no embedding search and no recall across sessions.

## API

```bash
# Two runs in one conversation.
curl -X POST localhost:8000/executions \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"mission_id": "<mission_id>", "session_id": "sess-demo-1",
       "input": {"message": "List the open items"}}'

curl -X POST localhost:8000/executions \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"mission_id": "<mission_id>", "session_id": "sess-demo-1",
       "input": {"message": "Close the first item you just listed"}}'

# The whole conversation, oldest first.
curl localhost:8000/sessions/sess-demo-1 -H "X-API-Key: $API_KEY"

# Executions of one session, newest first.
curl "localhost:8000/executions?session_id=sess-demo-1&limit=50" \
  -H "X-API-Key: $API_KEY"
```

`GET /sessions/{id}` is a 404 when the session has no executions and a 422 for a
malformed id. `GET /executions?session_id=...` returns `[]` for an unknown id.

`/threads` and `/runs` offer the same data under other names: a thread is a
session, a run is an execution (`app/routers/threads.py`).

## Tracing a session

`runtime/tracing.py` puts the session on every trace:

- **LangSmith:** metadata `session_id` and tag `session:<id>` on the whole trace
  tree of an execution.
- **MLflow:** one run per execution, named `execution-<execution_id>` and tagged
  with `session_id`, `execution_id`, `mission_id` and `agent_id`. Search with
  `tags.session_id = '<id>'`.

Tracing never fails an execution. `llm_usage` and `audit_logs` carry only
`execution_id`; join them to `executions` to add up a session.

## Limits of the design

- **History is text, not graph state.** The checkpointer thread belongs to the
  mission runtime generation and is shared by its executions, but a new turn always
  starts the graph from the beginning. Only a run that wrote the checkpoint itself
  can continue from it.
- **Evidence is never shown in history**, only its count. Read it with
  `GET /executions/{id}/result`.
- **Long conversations are cut, not summarised.**
- **Turns answered by the router** (`fast_answer`, clarifying questions) are visible
  to the router, but the worker's agent does not see them: they carry no mission
  runtime id.
