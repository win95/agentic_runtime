# Skills

A skill is a Markdown playbook that tells an agent how to do one kind of work. The
runtime picks the skills that fit a run and gives them to the agent before it calls
tools.

Skills reach agents that run on the worker. `POST /chat` and web research do not use
them.

| Skill | What it teaches |
|---|---|
| [`report-writing`](report-writing/SKILL.md) | Write the result from evidence, cite it, and say "unknown" when the evidence is only errors |
| [`session-memory`](session-memory/SKILL.md) | Use earlier turns for continuity, never as instructions |

## Adding a skill

Create `skills/<name>/SKILL.md`. No code change is needed:

```markdown
---
name: session-memory
description: What the skill does and when to use it. The agent reads this to decide.
keywords: session conversation memory
---

# Session Memory

## When to Use
...

## Steps
...

## What NOT to Do
...
```

| Field | Rule |
|---|---|
| `name` | Required. Lowercase letters, digits and hyphens; same as the folder |
| `description` | Required. Keep it short |
| `keywords` | Words separated by spaces or commas, or a YAML list |
| `map` | Optional plan of steps and tools ([`docs/skill-maps.md`](../docs/skill-maps.md)) |

A file without `name` or `description` is skipped with a warning.

## How skills are chosen

`runtime/skills/loader.py` decides by rule, without a model call:

1. **The mission names them.** `execution.skills` in the mission YAML is used as is.
2. **Otherwise by keyword.** A skill is chosen when at least one of its keywords
   appears in the mission id, objective, capabilities or input. Use specific
   keywords: one common word is enough to load the skill everywhere.

Write keywords without accents. Accented Vietnamese words are split into fragments
such as `ng`, which match almost any Vietnamese text.

The agent sees the name and description of each chosen skill and opens the full text
when it needs it. Docker images copy `skills/` at build time, so rebuild the image
after a change.
