# Cloudflare Workers AI as an LLM provider

`LLM_PROVIDER=cloudflare` routes every agent LLM call on the global
provider, and every embedding, through Cloudflare Workers AI instead of
the LiteLLM proxy. Agents with `provider: anthropic` in their YAML are not
affected: they call the Anthropic API directly. Both seeded agents do, so
today this provider only matters for the router, embeddings
and any new agent with `provider: openai`. No proxy process is needed. The factory (`runtime/llm_factory.py`)
builds the same `langchain_openai` clients, pointed at Workers AI's
OpenAI-compatible endpoint:

```
https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1
```

## Setup

All of these go in the shared `.env`:

| Var | Value |
| --- | --- |
| `LLM_PROVIDER` | `cloudflare` |
| `CLOUDFLARE_ACCOUNT_ID` | Your Cloudflare account id. **Not a secret** — it is in your dashboard URLs. |
| `CLOUDFLARE_API_TOKEN` | A Workers AI API token (dash → AI → Workers AI → Use REST API → Create API Token). **Secret — paste it into your own `.env` only, never commit it, never send it in chat.** |
| `LLM_MODEL` | `@cf/qwen/qwen3.8-27b` |
| `EMBEDDING_MODEL` | `@cf/qwen/qwen3-embedding-0.6b` |

Create the token from the Workers AI page; it carries the Workers AI
permission only. It cannot list accounts (`GET /client/v4/accounts`
returns an empty list) — that is expected, not an error.

## What it changes

- Chat models and embeddings on the global provider go through the factory.
  Nothing else in the pipeline changes.
- **Per-agent model pins still apply — except Anthropic-direct
  agents.** Agents whose YAML says `provider: openai` (the
  `make new-agent` template default) follow the global provider, with the
  model stored in their AgentVersion at seed time (`${LLM_MODEL}` in the
  template).
  Agents whose YAML says `provider: anthropic` do **not** follow this
  provider: they run Claude **directly via the Anthropic API**
  (`ANTHROPIC_API_KEY`), ignoring `LLM_PROVIDER`; their model must be
  a direct-API id such as `claude-haiku-5-5`, not a name registered on
  the proxy — see `docs/anthropic-direct.md`.
  After any model change, re-seed (`make seed-agent`) — it creates a
  new AgentVersion.
- `EMBEDDING_MODEL=@cf/qwen/qwen3-embedding-0.6b` produces 1024-dim
  vectors, the same dimension as the existing Qdrant collections —
  switching the embedding provider to Workers AI does **not** require
  re-indexing, as long as the model stays qwen3-embedding-0.6b.

## Provider quirks

**System message must be first.** Workers AI rejects any request
whose system message is not the first message (HTTP 400 "System
message must be at the beginning"). The runtime can legitimately
produce a second system message mid-list: the `retrieval_context`
hook injects retrieved context as a SystemMessage after the user
message, so a hybrid run sends `[system, human, system]`, which the
LiteLLM proxy accepts and Workers AI does not. The factory fixes it
for every provider: `runtime/llm_factory.py` builds a
`_SystemFirstChatOpenAI` that merges all system messages into one
leading message at the generation choke point
(`merge_system_messages`; string contents joined, content-block
lists concatenated). The merge is semantics-preserving — the model
sees the same system text, in one message, first.

## Measured cost

Free tier: 10,000 neurons/day. Measured on this account:

- `@cf/qwen/qwen3.8-27b`, one short Vietnamese answer
  (~43 prompt + ~100 completion tokens): **~26–31 neurons, ~26 s**.
- `@cf/meta/llama-3.1-8b-instruct`, same style of call: **~1.1 neurons**.
- `@cf/qwen/qwen3-embedding-0.6b`, 3 short Vietnamese sentences:
  **~0.03 neurons**. Embedding is effectively free at this scale.

The 27B model costs ~27x the 8B one per short answer. At ~30
neurons per short turn, the free quota covers roughly 300 short
turns/day. A full agent run costs far more than a short turn, because
every call carries the whole system prompt, skills and evidence (several
thousand tokens). Past the quota the API answers HTTP 429 (error 4006);
use the 8B model for cheap runs.

## Switching back

```env
LLM_PROVIDER=litellm
LLM_MODEL=<model name registered on your LiteLLM proxy>
EMBEDDING_MODEL=<embedding model name registered on your proxy>
```

Then restart the API and the worker. Agents whose YAML pins `${LLM_MODEL}`
keep the model stored at seed time, so re-seed them too.
