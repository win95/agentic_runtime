# Amazon Bedrock as LLM provider

`LLM_PROVIDER=bedrock` uses `langchain-aws` (boto3) — no LiteLLM proxy.

## Setup

1. `aws login --profile default` (or set `AWS_PROFILE`).
2. Enable models in Bedrock console (Anthropic FTU if needed).
3. File chung `.env`:

```env
LLM_PROVIDER=bedrock
AWS_REGION=ap-southeast-2
AWS_PROFILE=default
LLM_MODEL=amazon.nova-micro-v1:0
EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
```

Anthropic on-demand from Sydney often needs an inference profile, e.g.
`au.anthropic.claude-haiku-4-5-20251001-v1:0`, not the bare foundation-model id.

4. `pip install -e .` (pulls `langchain-aws`).
5. Credentials from `aws login` need `pip install 'botocore[crt]'` in the same venv.

Smoke test: `python scripts/manual/probe_llm.py --embed "hello"`.

Enable models (CLI): `scripts/manual/bedrock_enable_models.sh` (FTU + marketplace
agreement). If you still get **Error 002**, the project must allow Bedrock in
[AWS Settings](https://settings.aws.com/) (e.g. paid plan) — not fixable by CLI alone.

## Cheaper models

| Use | Suggested `LLM_MODEL` |
|-----|------------------------|
| Lowest cost | `amazon.nova-micro-v1:0` |
| Balanced cost/quality | `au.anthropic.claude-haiku-5-5` |
| Prior generation | `au.anthropic.claude-haiku-4-5-20251001-v1:0` |

`LLM_ENABLE_THINKING` applies only to Qwen-style models on LiteLLM/Cloudflare.