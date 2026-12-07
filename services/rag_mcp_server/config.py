"""RAG MCP service settings — env-only, no platform app imports."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: str = "dev"
    rag_service_database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/rag_service",
        validation_alias=AliasChoices("RAG_SERVICE_DATABASE_URL", "DATABASE_URL"),
    )
    rag_service_async_database_url: str = ""

    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_hours: int = 24

    api_key: str = Field(
        default="",
        validation_alias=AliasChoices("RAG_SERVICE_API_KEY", "API_KEY"),
    )

    celery_broker_url: str = "redis://localhost:6379/3"
    celery_result_backend: str = "redis://localhost:6379/4"

    llm_provider: str = "litellm"
    llm_api_base: str = ""
    llm_api_key: str = ""
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""

    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_model_index: str = ""
    embedding_model_query: str = ""

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "technical_documents"
    qdrant_worker_collection: str = "lark_worker_documents"
    qdrant_payload_batch_size: int = 100
    qdrant_substrate_ttl_seconds: int = 60

    graph_database_backend: str = "neo4j"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "changeme"
    neo4j_database: str = "neo4j"
    graph_features_enabled: bool = True
    projection_drain_interval_seconds: int = 60
    projection_drain_batch_size: int = 32
    projection_max_attempts: int = 5

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_bucket: str = "agentic-runtime"
    minio_documents_bucket: str = "documents"
    minio_secure: bool = False
    minio_region: str = "us-east-1"

    ingest_interval_seconds: int = 1800
    ingest_inbox_dir: str = "services/rag_mcp_server/rag/ingest/inbox"
    ingest_use_minio: bool = False
    ingest_minio_bucket: str = "ingest-inbox"

    retrieval_hub_degree: int = 50
    retrieval_hub_located_in_weight: float = 0.15
    retrieval_hop_decay: float = 0.6
    retrieval_max_fanout_per_type: int = 10
    retrieval_max_expansion_nodes: int = 50
    retrieval_default_timeout_seconds: float = 0.15
    retrieval_live_adjacency_timeout_seconds: float = 0.30
    retrieval_max_live_adjacency_nodes: int = 200
    retrieval_gazetteer_refresh_min_interval_seconds: int = 60
    retrieval_max_execution_retrievers: int = 32
    retrieval_total_budget_tokens: int = 3000
    retrieval_graph_reserve_tokens: int = 200
    retrieval_max_triples: int = 20
    retrieval_max_chunks_per_doc: int = 2
    retrieval_max_variants: int = 3
    retrieval_low_top1_vec: float = 0.35
    retrieval_small_margin_vec: float = 0.15
    retrieval_ppr_restart_prob: float = 0.5
    retrieval_ppr_max_iter: int = 200
    retrieval_ppr_tol: float = 1e-9
    embedding_cache_ttl_seconds: int = 300
    embedding_cache_max_entries: int = 512

    mcp_mount_path: str = "/mcp"
    mcp_transport: Literal["sse", "streamable_http"] = "streamable_http"

    @property
    def cloudflare_api_base(self) -> str:
        return (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cloudflare_account_id}/ai/v1"
        )

    @property
    def resolved_async_database_url(self) -> str:
        if self.rag_service_async_database_url:
            return self.rag_service_async_database_url
        url = self.rag_service_database_url
        if url.startswith("postgresql+psycopg://"):
            return url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+asyncpg://", 1)
        return url

    @property
    def resolved_embedding_api_base(self) -> str:
        if self.embedding_api_base:
            return self.embedding_api_base
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_base
        return self.llm_api_base

    @property
    def resolved_embedding_api_key(self) -> str:
        if self.embedding_api_key:
            return self.embedding_api_key
        if self.llm_provider == "cloudflare":
            return self.cloudflare_api_token
        return self.llm_api_key

    @property
    def resolved_embedding_model_index(self) -> str:
        return self.embedding_model_index or self.embedding_model

    @property
    def resolved_embedding_model_query(self) -> str:
        return self.embedding_model_query or self.embedding_model


settings = Settings()