# Human-in-the-loop interrupts (`interrupt_on`)

A mission can name tools that must wait for a human decision. When the agent calls
one, the run pauses with status `INTERRUPTED`. After approve or reject, the *same*
execution continues with its history and evidence intact.

No mission in `seeds/missions/` uses it today; it is opt-in per mission.

This is separate from the `request_permission` hook ([`hooks.md`](hooks.md)), which
guards tools that declare `destructive_target_args` and starts the run again after
approval. A mission may use either.

## Enabling it

In the mission YAML, under `execution`:

```yaml
execution:
  mode: autonomous
  interrupt_on:
    <tool_name>: true
    <other_tool_name>:
      allowed_decisions: [approve, reject]
      description: "This cannot be undone."
```

A tool maps to `true` or to a config with `allowed_decisions` and `description`
only. An invalid value fails the run. A misspelled *tool name* is not detected: the
real tool then runs without asking, so check the names against the mission's tools.

Interrupts need a Postgres checkpointer:

1. Install the extra: `pip install -e ".[postgres-checkpoint]"`.
2. Set `CHECKPOINT_ENABLED=true`.
3. Restart the worker. It creates the checkpoint tables when it starts.

Without a checkpointer the run is refused. When `ENVIRONMENT` is `dev` (the
default) or `test`, it falls back to memory instead: pause and resume then work
only inside the same process.

## Pause and resume

1. The agent calls a gated tool. The worker stores `status: INTERRUPTED` and the
   pending calls in `output.interrupt`:

   ```json
   {"requests": [{"tool": "<tool_name>", "args": {}}],
    "allowed_decisions": ["approve", "reject"]}
   ```

   `finished_at` stays empty.
2. A human sends `POST /executions/{id}/resume` with `{"decision": "approve"}` or
   `{"decision": "reject"}`.

   | Response | When |
   |---|---|
   | 404 | The run does not exist or belongs to another user |
   | 409 | The run is not `INTERRUPTED` |
   | 422 | Any other decision |
   | 502 | The queue is down; the run stays paused |

3. The worker continues the execution. Approve runs every pending call. Reject
   skips them and tells the agent not to call the tool again.
4. A later gated call pauses the run again, up to
   `harness.flow_subgraph.max_interrupts_per_run` times (default 10).

The final result replaces the one saved at the pause.

## Limits

- **Approve or reject only.** Changing the arguments or answering in place of the
  tool is not supported, and one decision covers all pending calls.
- **Not in flow mode.** A mission with `harness.flow_subgraph.enabled` and
  `interrupt_on` fails with a clear error.
- **A pause does not last forever.** After `MISSION_RUNTIME_SESSION_MAX_AGE_DAYS`
  (default 1) without activity, or once another turn has run in the same session,
  the checkpoint can no longer be used and the resumed run fails.
- **A paused run cannot be cancelled.** `POST /executions/{id}/cancel` only affects
  queued and running executions. Reject it instead.
