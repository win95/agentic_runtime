"""Application settings — everything comes from the environment."""

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Platform
    app_name: str = "agentic-runtime"
    environment: str = "dev"
    # Empty => API-key auth disabled (DEV ONLY). Production must set API_KEY.
    api_key: str = ""
    # JWT secret shared with the user service (services/user_service):
    # the service signs tokens with it, this API verifies them. Empty =
    # JWT auth is not configured (Bearer tokens are ignored). The two
    # values MUST match wherever both services run.
    jwt_secret: str = ""

    # User service (services/user_service) — for the Lark user sync
    # (POST /lark/users/sync, agent_lark_me D-LARK-11). The platform
    # calls the service's admin identity endpoints with a shared
    # service key (X-Service-Key), NOT a minted admin JWT: the user
    # service requires a JWT sub to be an existing User row, and the
    # platform cannot know an admin's id. The key must match
    # USER_SERVICE_API_KEY in the user service's env.
    user_service_url: str = "http://localhost:8001"
    user_service_api_key: str = ""

    # PostgreSQL (missions, agents, tools, executions, results)
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/agentic_runtime"

    # Celery + Redis
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # Base URL of the user's LiteLLM proxy, e.g. http://localhost:4000.
    # Placeholder default only — the user MUST set the real URL.
    llm_api_base: str = "http://localhost:4000"
    # API key for the LiteLLM proxy. Empty by default; required at runtime.
    llm_api_key: str = ""
    # Model name AS REGISTERED ON THE USER'S LiteLLM PROXY
    # (e.g. gpt-4o-mini). The proxy routes by this name.
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    # Reasoning (thinking) per role. The factory ALWAYS sends
    # chat_template_kwargs {"enable_thinking": <bool>} explicitly: some
    # models (Gemma 4 on Workers AI) think by default when the kwarg is
    # omitted, so "off" must be sent, not left unsent. Verified live
    # 2026-11-27 (qwen3-8b on LiteLLM) and 2026-12-03 (Gemma 4 and
    # Llama 4 Scout on Workers AI — Scout ignores the kwarg).
    #   - router (fast pre-worker classifier): always off, not a setting.
    #   - agent (deep agent, incl. scheduled remind/sync runs):
    #     AGENT_LLM_ENABLE_THINKING, default on.
    #   - every other model call (flow route classifier, retrieval
    #     query expansion, probes): LLM_ENABLE_THINKING, default off.
    llm_enable_thinking: bool = False
    agent_llm_enable_thinking: bool = True
    # How the agent's reasoning is spread over a tool loop (only
    # applies while agent_llm_enable_thinking is true):
    #   auto        thinking on every call (default). Gemma
    #               self-regulates depth (~0-20 tokens on easy
    #               turns, 150-400 on harder ones). Output is
    #               capped at AUTO_THINKING_MAX_TOKENS (2,048)
    #               so a runaway thought cannot eat the 8,192
    #               reserve (~50 s vs ~200 s at 40 tok/s).
    #   always      thinking on every call, full output reserve.
    #   first_turn  thinking on until the first tool result
    #               arrives, off after that (each later think
    #               cost 150-700 tokens ≈ 4-20 s, measured
    #               2026-12-03).
    #   off         thinking off for every agent call.
    agent_llm_thinking_mode: Literal["auto", "always", "first_turn", "off"] = "auto"
    # Fast router model (pre-worker classification of chat turns).
    # Empty = no global override: a mission's harness.router.model wins
    # when set, else the router falls back to the mission agent's
    # model. Set ROUTER_LLM_MODEL to point every router at one small,
    # fast model without touching the deep agent's LLM_MODEL.
    router_llm_model: str = ""
    # Per-role output caps (max_tokens) — group 4, 2026-12-10. Output
    # tokens are the priciest kind (Haiku output is 5x its input
    # price), and until now every role shared one 8,192-token reserve
    # (OUTPUT_RESERVE_TOKENS) — or the 2,048 AUTO_THINKING cap on the
    # OpenAI path with thinking mode "auto". Each role gets its own
    # cap, applied in runtime/llm_factory.build_chat_model; an
    # explicit max_tokens= passed by the caller still wins.
    router_llm_max_tokens: int = 512
    agent_llm_max_tokens: int = 4000
    worker_llm_max_tokens: int = 8192

    # The MLflow LLM judge has its OWN provider/model, independent of
    # LLM_PROVIDER (which the router and other roles depend on).
    # Empty = follow the evaluated mission's agent: its active version's
    # provider and model (agent_lark_me -> anthropic / LLM_MODEL).
    # "anthropic" runs the judge via MLflow's anthropic:/<model> URI with
    # ANTHROPIC_API_KEY; any other value uses the global
    # OpenAI-compatible provider (LLM_API_BASE / Cloudflare).
    judge_provider: str = ""
    judge_model: str = ""

    # Region and optional CLI profile for boto3 credential chain.
    # LLM_MODEL / EMBEDDING_MODEL are Bedrock model or inference profile IDs
    # (e.g. amazon.nova-micro-v1:0, amazon.titan-embed-text-v2:0).
    aws_region: str = ""
    aws_profile: str = ""

    # "litellm" (default): the user's LiteLLM proxy above.
    # "bedrock": Amazon Bedrock Converse API via langchain-aws (no proxy).
    # "cloudflare": Cloudflare Workers AI via its OpenAI-compatible
    # /ai/v1 endpoint — no proxy needed. Needs CLOUDFLARE_ACCOUNT_ID
    # (not a secret, it appears in dashboard URLs) +
    # CLOUDFLARE_API_TOKEN (a Workers AI API token). With this provider
    # LLM_MODEL must be a Workers AI model name, e.g.
    # @cf/qwen/qwen3.8-27b, and EMBEDDING_MODEL e.g.
    # @cf/qwen/qwen3-embedding-0.6b. See docs/cloudflare-workers-ai.md.
    # "anthropic": Anthropic Messages API DIRECT (no proxy) via
    # langchain-anthropic — needs ANTHROPIC_API_KEY below. The global
    # switch is rarely anthropic itself: per-agent provider overrides
    # (agent_llm_provider) are how agent_lark_me / agent_lark_worker
    # run Claude while the rest of the runtime stays on the global
    # provider. See docs/anthropic-direct.md.
    llm_provider: str = "litellm"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    # Direct Anthropic API key (Anthropic console). Only used on the
    # anthropic provider path — never sent to the LiteLLM proxy or
    # Cloudflare. Empty = the anthropic path fails closed in
    # require_llm_config with an actionable error.
    anthropic_api_key: str = ""
    # Per-agent LLM provider override (2026-12-08, direct Anthropic).
    # Set ONLY via model_copy in runtime/mission_graph.py, from the
    # agent's seeded version provider (AgentVersion.provider) — never
    # from the environment, never on the global Settings. Empty means
    # "follow the global llm_provider". The seed YAMLs use "openai" as
    # the legacy label for "the global OpenAI-compatible provider"
    # (LiteLLM proxy / Cloudflare) — it maps back to the global
    # provider, never to a real provider named openai (there is none).
    # The router deliberately never sets this (runtime/router/model.py)
    # so it stays on the global provider. Embeddings ignore it entirely.
    # NEVER override llm_provider itself per-agent: resolved_llm_api_base
    # / resolved_llm_api_key derive from llm_provider, so flipping it
    # would re-point the base URL / key of every other agent.
    agent_llm_provider: str = ""

    # Empty base/key => reuse the LLM proxy values above.
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    # Embedding model name AS REGISTERED ON THE USER'S LiteLLM PROXY
    # (e.g. text-embedding-3-small). The vector dimension is detected
    # from a probe embedding at collection-creation time, never hardcoded.
    embedding_model: str = "text-embedding-3-small"
    # Per-part embedding model overrides (optional). Each part of the
    # retrieval pipeline may use its own embedding model later; when an
    # override is empty/unset, that part falls back to EMBEDDING_MODEL
    # above, so today everything still shares one model. The two models
    # MUST produce compatible vectors (same dimension / vector space):
    # changing the index model requires re-indexing Qdrant, and a query
    # model with a different dimension cannot search the collection.
    embedding_model_index: str = ""
    embedding_model_query: str = ""

    # LangSmith — observability only, never the source of execution state.
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "agentic-runtime"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Qdrant (document embeddings / RAG)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "technical_documents"
    # Dedicated RAG collection for the agent_lark_worker (B3, D6):
    # Lark Base / Lark Docs / manually uploaded documents ingested
    # for the worker live here, never in the technical corpus above.
    # The lark_me mission declares it as execution.retrieval.collection
    # (same value — keep the two in sync when renaming).
    qdrant_worker_collection: str = "lark_worker_documents"

    # Neo4j (ontology projection / knowledge graph)
    graph_database_backend: str = "neo4j"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "changeme"
    neo4j_database: str = "neo4j"
    graph_features_enabled: bool = True
    projection_drain_interval_seconds: int = 60
    projection_drain_batch_size: int = 32
    # Poison handling: a projection row that fails this many times is
    # marked status="dead" and never re-claimed (see docs/ontology.md).
    projection_max_attempts: int = 5

    # MinIO (files, artifacts, reports)
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_bucket: str = "agentic-runtime"
    minio_reports_bucket: str = "reports"
    minio_documents_bucket: str = "documents"
    minio_secure: bool = False
    minio_region: str = "us-east-1"
    # Presigned GET URLs for artifact objects (browser/host access). Empty
    # endpoint => reuse MINIO_ENDPOINT (e.g. localhost:9000 on the host).
    minio_presign_endpoint: str = ""
    minio_presign_secure: bool = False
    minio_artifacts_presign_ttl_seconds: int = 86400

    # MLflow (primary observability: tracing, eval, prompt registry)
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "agentic-runtime"
    mlflow_tracing_enabled: bool = True

    # MCP — one server per name, configured by env only. Each server
    # has its own URL/transport/capability map; empty URL = that
    # server is off. Lark server (official @larksuiteoapi/lark-mcp,
    # mcp-tools service) and hotel server (mock/real PMS).
    lark_mcp_server_url: str = ""
    lark_mcp_transport: str = "streamable_http"
    hotel_mcp_server_url: str = ""
    hotel_mcp_transport: str = "streamable_http"
    # Layer 4: which capability each MCP tool belongs to, as a JSON
    # object {"tool_name": "capability"}, one map per server. An MCP
    # tool with no mapping in its server's map is DENIED (never handed
    # to an agent) — MCP tool descriptions are untrusted prompt
    # content, so unknown tools are not trusted. MCP tools are
    # treated as writes (read_only=False) because their side effects
    # are unknown to this codebase.
    lark_mcp_tool_capabilities: str = ""
    hotel_mcp_tool_capabilities: str = ""
    # RAG MCP service (documents, hybrid retrieval, worker collection).
    rag_service_url: str = "http://localhost:8002"
    rag_mcp_server_url: str = ""
    rag_mcp_transport: str = "streamable_http"
    rag_mcp_tool_capabilities: str = ""
    # AWING Base MCP server (Sales CRM on Lark Base, agent_manager_crm):
    # streamable-http on the host (127.0.0.1:8008/mcp outside Docker;
    # host.docker.internal:8008/mcp inside Docker — 127.0.0.1 in a
    # container is the container itself, not the host).
    awing_base_mcp_server_url: str = ""
    awing_base_mcp_transport: str = "streamable_http"
    awing_base_mcp_tool_capabilities: str = ""
    # Service API key the rag server checks (X-API-Key) on its REST
    # routes and its /mcp endpoint; the MCP adapter and the RAG MCP
    # client send it on every rag connection. Same lookup as the rag
    # service (services/rag_mcp_server/config.py): RAG_SERVICE_API_KEY,
    # else API_KEY — so both sides agree when only API_KEY is set.
    rag_service_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("RAG_SERVICE_API_KEY", "API_KEY"),
    )
    # Startup config-drift check (runtime/tools/mcp_config_check.py):
    # API lifespan + Celery worker_init compare the MCP capability maps
    # above with the tools the seeded skills/missions use and log ONE
    # warning listing the missing tools / unbacked capabilities.
    # strict=True makes a drift fail startup instead (default: warn only).
    config_drift_check: bool = True
    config_drift_strict: bool = False

    # Webhook URL for the workspace's Incoming Webhook app. Empty =
    # notifications disabled (the notifier is a silent no-op); the URL
    # is a secret, it lives only in .env, never in the repo.
    slack_webhook_url: str = ""
    # Documentary only for now: an Incoming Webhook posts to the channel
    # configured when the webhook was created, not to this value. Kept
    # so the intended target channel is explicit in config.
    slack_channel: str = "#agent-activity"
    # Master switch: False disables all Slack notifications even when
    # a webhook URL is set.
    slack_notifications_enabled: bool = True

    # The Deep Agent's file tools + `execute` run inside one
    # OpenSandbox sandbox per session — but ONLY when sandbox_enabled
    # is true AND the mission opts in (execution.sandbox: true) AND
    # the execution has a session_id. Everything else keeps the
    # in-memory StateBackend. The server must be running first
    # (see docs/sandbox.md); the API key is a secret, it lives only
    # in .env, never in the repo. The image MUST contain python3:
    # deepagents' file helpers run a small Python script inside the
    # sandbox.
    sandbox_enabled: bool = False
    sandbox_domain: str = "localhost:8080"
    sandbox_api_key: str = ""
    sandbox_image: str = "python:3.12-slim"
    # True when the server runs in Docker and this client on the host
    # (sandbox container IPs unreachable — traffic goes via the server
    # proxy instead).
    sandbox_use_server_proxy: bool = False
    # Beat reaps sandboxes idle longer than this (seconds).
    sandbox_idle_ttl_seconds: int = 3600

    # Mission harness index: ``db`` reads missions.execution_config.harness
    # from Postgres (per-row seed YAML fallback when the key is missing);
    # ``seed`` loads only seeds/missions/*.yaml (tests / no DB).
    harness_source: Literal["db", "seed"] = "db"
    harness_index_ttl_seconds: int = 30
    harness_index_db_timeout_seconds: float = 2.0
    # Runtime
    checkpoint_enabled: bool = False
    # Mission runtime (docs/mission-runtime.md, pha 3, F5/F9/F10/F11):
    # config, never hard-coded in code. todo_max caps one runtime's
    # active todo list — a proposal past the cap waits for the F11
    # human approval instead of being added directly.
    # session_max_age_days bounds "continue the same runtime" (F5,
    # enforced in phase 4 — phase 3 only records created_at). The
    # active-mode round cap (F9+F10) is enforced in phase 5.
    mission_runtime_todo_max: int = 20
    mission_runtime_active_max_cycles: int = 5
    mission_runtime_session_max_age_days: int = 1
    # Active mode (cycle model, 2026-12-09): the beat sweeps active
    # runtimes every tick minutes; a cycle chains rounds until the
    # todo list is empty, then rests cycle_rest minutes before the
    # next cycle; max_cycles completed cycles deactivate the runtime,
    # and max_todos_per_cycle bounds the rounds of one cycle.
    # Rest 60 min (= 1h) and 20 todos/cycle: tran's decision 2026-12-09.
    mission_runtime_active_tick_minutes: int = 5
    mission_runtime_active_cycle_rest_minutes: int = 60
    mission_runtime_active_max_todos_per_cycle: int = 20
    # No-progress stop (2026-12-10): a todo with this many CONSECUTIVE
    # stagnant rounds in one cycle is not chained again that cycle.
    mission_runtime_active_no_progress_limit: int = 3
    # Anti-spam (2026-12-10): scheduled/active runs send at most this
    # many DMs per user per day (interactive DMs are not capped).
    mission_runtime_scheduled_dm_per_user_per_day: int = 3
    # Work-state cap (phase 4, B3 cách (ii)): max JSON size of one
    # runtime's stored leftovers (artifacts + last outcome). The
    # outcome text shrinks first, then the oldest artifacts drop.
    mission_runtime_work_state_max_chars: int = 8000
    # Worker budget (phase 6, W2): the worker subagent's OWN pool,
    # separate from the main agent's tool_budget. Tran 2026-12-10: the
    # real bound is TOKENS, the call cap is only a loop ceiling.
    # max_tool_calls (default 100) is the total tool calls a worker may
    # make in one run — a runaway-loop ceiling, not the working limit.
    # max_tokens (default 300000, MISSION_RUNTIME_WORKER_MAX_TOKENS) is
    # the cumulative UNCACHED input + output tokens of the worker's
    # MODEL calls in one run, read from each response's real usage
    # metadata: input_tokens minus the cache-read part
    # (input_token_details.cache_read / cache_read_input_tokens), plus
    # output_tokens; cache writes count (processed for the first time).
    # A provider that reports no cache field is counted in full. An
    # estimate from the prompt/reply text is used only when a response
    # carries no usage at all. worker_usage also reports the raw total
    # and the cached tokens. At ~90% the worker is told to write, upload
    # and return now; at 100% its tool calls are denied and the run
    # returns its partial result + the stop reason. 0 = token cap off.
    # max_result_tokens is the worker's total tool-RESULT token cap
    # (default 0 = OFF). Per-mission YAML override:
    # execution.worker_budget in the mission YAML.
    mission_runtime_worker_max_tool_calls: int = 100
    mission_runtime_worker_max_tokens: int = 300000
    mission_runtime_worker_max_result_tokens: int = 0
    # Execution cost caps (group 1, 2026-12-10): USD, not tokens.
    # The price table is JSON {"model": {"input_usd_per_mtok": x,
    # "output_usd_per_mtok": y}} merged over the built-in table in
    # runtime/llm_cost.py (claude-haiku-5-5: 0.10 in / 0.50 out per
    # MTok, base tier). A model missing from the table costs $0 here
    # — its spend is governed by the neuron quota (group 5), not USD.
    # Caps: $0.50/execution (checked in the middleware alongside the
    # worker token budget — whichever hits first stops the run with a
    # partial result), $5/mission/day and $20/day account breaker
    # (checked at dispatch: scheduled/active runs pause until
    # tomorrow; interactive runs keep a halved worker budget).
    llm_cost_table_json: str = ""
    cost_cap_execution_usd: float = 0.50
    cost_cap_mission_day_usd: float = 5.0
    cost_cap_account_day_usd: float = 20.0
    cost_cap_degraded_worker_budget_ratio: float = 0.5
    # Group 6: work_state older than this (days) is marked stale in
    # the prompt ("verify before acting"). The RAG 7-day target has
    # no config yet — retrieved docs carry no timestamp (see
    # runtime/mission_runtime.py::render_work_state_block), so there
    # is nothing to enforce it against until ingest stores one.
    freshness_work_state_max_age_days: float = 1.0
    # Group 7: a todo that hit the worker token cap last cycle while
    # still making progress earns a higher worker budget next cycle
    # (factor x base, capped at the ceiling — never above it).
    adaptive_worker_budget_factor: float = 1.5
    adaptive_worker_budget_ceiling_tokens: int = 600000
    # Web extraction (worker, tavily_extract): max characters kept per
    # page (tran 2026-12-10; evidence: live traces of the gold-CSV
    # request). Page sizes seen: 2.2k, 2.4k, 2.8k, 8.0k, 11.1k chars for
    # real article/table pages, and one 192k-char xlsx dump whose first
    # 20000 chars cost ~33k tokens on every later model call. 10000
    # keeps 5 of those 6 pages whole; a longer page returns `truncated`
    # + `total_chars` and the worker reads more with `offset`.
    tavily_extract_page_chars: int = 10000
    # Local time zone the agent reports times in (session history turn
    # times, the "current date" line handed to the worker). IANA name.
    agent_timezone: str = "Asia/Saigon"
    execution_timeout_seconds: int = 3600
    # Celery: must exceed worst-case task runtime so unacked work is not redelivered early.
    celery_visibility_timeout_seconds: int = 0  # 0 => execution_timeout + 600
    # Mark RUNNING executions stale after this many seconds (reaper / reclaim).
    execution_stale_running_seconds: int = 7200
    # Flow subgraph: each flow may run multiple model+tool steps; 80 is
    # above the historical 50 default to tolerate multi-tool flows
    # without changing the small-model router contract.
    graph_recursion_limit: int = 80
    llm_request_timeout_seconds: int = 120
    llm_request_max_retries: int = 2
    # Context window (tokens) — the root of every ratio budget in
    # runtime/context_budget.py (SYSTEM 1/32, TOOL_DEFINITIONS 1/16,
    # SKILLS 1/16, RETRIEVAL 1/4, HISTORY 1/4, TOOL_RESULT 375/1024,
    # TOTAL_TRIM 4/5): changing it rescales all of them. Default is
    # the 256,000-token window of @cf/google/gemma-4-26b-a4b-it.
    # Read lazily by runtime/context_budget.py (see its resolver), so
    # importing the budget module never pulls Settings in at top level.
    max_context_tokens: int = 256000
    guest_default_locale: str = "en"
    # Guest channel: when reply_to_guest is missing after reprompt (locale templates).
    guest_reply_generic_fallback: str = (
        "We could not deliver a reply at this time. Please try again or contact the front desk."
    )
    guest_reply_generic_fallback_vi: str = (
        "Hiện chưa gửi được phản hồi. Vui lòng thử lại hoặc liên hệ lễ tân để được hỗ trợ."
    )
    policy_unavailable_reply_template: str = (
        "The requested policy information is not available in our documents. "
        "Please contact the front desk for assistance."
    )
    policy_unavailable_reply_template_vi: str = (
        "Chưa tìm thấy thông tin chính sách phù hợp trong tài liệu. "
        "Vui lòng liên hệ lễ tân để được hỗ trợ."
    )
    guest_quote_booking_offer: str = "If you would like to book, let us know and we can proceed."
    guest_quote_booking_offer_vi: str = (
        "Nếu anh/chị muốn đặt phòng, vui lòng cho biết để chúng tôi hỗ trợ tiếp."
    )

    # Batch ingest (Option B): files in a local inbox dir, or in the
    # MinIO ingest-inbox bucket when ingest_use_minio is true. Beat
    # runs the batch every ingest_interval_seconds (default 30 min).
    ingest_interval_seconds: int = 1800
    ingest_inbox_dir: str = "ingest/inbox"
    ingest_use_minio: bool = False
    ingest_minio_bucket: str = "ingest-inbox"

    # Moved here from module-level literals (2026-11-17 hardcode
    # cleanup): every default below equals the old literal, so
    # behaviour is unchanged unless the env overrides it. Modules
    # keep their old constant names as aliases of these settings.
    # Graph expansion caps + budgets (runtime/retrieval_graph.py).
    retrieval_hub_degree: int = 50
    retrieval_hub_located_in_weight: float = 0.15
    retrieval_hop_decay: float = 0.6
    retrieval_max_fanout_per_type: int = 10
    retrieval_max_expansion_nodes: int = 50
    retrieval_default_timeout_seconds: float = 0.15
    retrieval_live_adjacency_timeout_seconds: float = 0.30
    retrieval_max_live_adjacency_nodes: int = 200
    retrieval_gazetteer_refresh_min_interval_seconds: int = 60
    # One shared retriever per execution (runtime/retrieval_live.py).
    retrieval_max_execution_retrievers: int = 32
    # Context assembly budgets (runtime/retrieval_context.py).
    retrieval_total_budget_tokens: int = 3000
    retrieval_graph_reserve_tokens: int = 200
    retrieval_max_triples: int = 20
    retrieval_max_chunks_per_doc: int = 2
    # Expansion gating thresholds (runtime/retrieval_expansion.py).
    retrieval_max_variants: int = 3
    retrieval_low_top1_vec: float = 0.35
    retrieval_small_margin_vec: float = 0.15
    # Personalized PageRank (runtime/retrieval_ppr.py).
    retrieval_ppr_restart_prob: float = 0.5
    retrieval_ppr_max_iter: int = 200
    retrieval_ppr_tol: float = 1e-9
    # Process embedding cache (runtime/embedding_cache.py).
    embedding_cache_ttl_seconds: int = 300
    embedding_cache_max_entries: int = 512
    # Qdrant payload batching + substrate cache (infra/qdrant_client.py).
    qdrant_payload_batch_size: int = 100
    qdrant_substrate_ttl_seconds: int = 60

    @property
    def cloudflare_api_base(self) -> str:
        """Workers AI OpenAI-compatible base URL for this account."""
        return f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}/ai/v1"

    @property
    def resolved_llm_api_base(self) -> str:
        """Chat base URL for the selected provider."""
        if self.llm_provider == "bedrock":
            return ""
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_base
        return self.llm_api_base

    @property
    def resolved_llm_api_key(self) -> str:
        """Chat API key for the selected provider."""
        if self.llm_provider == "bedrock":
            return ""
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_token
        return self.llm_api_key

    @property
    def resolved_embedding_api_base(self) -> str:
        # Explicit EMBEDDING_API_BASE wins; otherwise the chat
        # provider's base (LiteLLM proxy or Workers AI /ai/v1).
        if self.embedding_api_base:
            return self.embedding_api_base
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_base
        return self.llm_api_base

    @property
    def resolved_embedding_api_key(self) -> str:
        # Explicit EMBEDDING_API_KEY wins; otherwise the chat
        # provider's key (LiteLLM proxy key or Workers AI token).
        if self.embedding_api_key:
            return self.embedding_api_key
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_token
        return self.llm_api_key

    @property
    def resolved_embedding_model_index(self) -> str:
        """Embedding model for index-time work (empty override = shared)."""
        return self.embedding_model_index or self.embedding_model

    @property
    def resolved_embedding_model_query(self) -> str:
        """Embedding model for query-time work (empty override = shared)."""
        return self.embedding_model_query or self.embedding_model

    @property
    def resolved_celery_visibility_timeout(self) -> int:
        if self.celery_visibility_timeout_seconds > 0:
            return self.celery_visibility_timeout_seconds
        return self.execution_timeout_seconds + 600

    @property
    def resolved_minio_presign_endpoint(self) -> str:
        return self.minio_presign_endpoint or self.minio_endpoint


settings = Settings()
