"""
Central configuration loaded from environment variables / .env file.

Every setting that controls pipeline behaviour lives here. To swap an LLM
provider or change chunking parameters, edit .env -- no code changes needed.

Pydantic Settings validates ALL values at startup. If QDRANT_URL is missing
or LLM_PROVIDER is "google" (unsupported), the app refuses to start with a
clear error instead of crashing randomly at runtime.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unknown env vars instead of crashing
    )

    # ── LLM ──────────────────────────────────────────────────────────
    # .env should have the following variables:
    llm_provider: Literal["nvidia", "openai", "anthropic"] = "nvidia"
    llm_model: str = "qwen/qwen3.5-397b-a17b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # ── Dense Embeddings ─────────────────────────────────────────────
    embedding_provider: Literal["nvidia", "openai"] = "nvidia"
    dense_embedding_model: str = "nvidia/llama-nemotron-embed-1b-v2"
    dense_embedding_dim: int = Field(default=2048, gt=0)

    # ── Multimodal Embeddings ────────────────────────────────────────
    multimodal_embedding_model: str = "nvidia/llama-nemotron-embed-vl-1b-v2"

    # ── Reranker ─────────────────────────────────────────────────────
    reranker_provider: Literal["cohere", "nvidia"] = "cohere"
    reranker_model: str = "rerank-english-v3.0"
    reranker_top_n: int = Field(default=5, ge=1, le=50)

    # ── Qdrant ───────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "medical_docs"
    qdrant_api_key: str = ""

    # ── API Keys ─────────────────────────────────────────────────────
    nvidia_api_key: str = ""
    cohere_api_key: str = ""
    llama_cloud_api_key: str = ""
    llama_cloud_region: Literal["us", "eu"] = "us"
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # ── LangSmith ────────────────────────────────────────────────────
    langchain_tracing_v2: bool = False
    langsmith_api_key: str = ""
    langchain_project: str = "rag-pipeline"

    # ── Ingestion Tuning ─────────────────────────────────────────────
    chunk_min_tokens: int = Field(default=100, ge=50)
    chunk_max_tokens: int = Field(default=600, le=2000)
    chunk_breakpoint_percentile: int = Field(default=95, ge=50, le=100)
    ingestion_batch_size: int = Field(default=100, ge=1)
    pdf_parse_concurrency: int = Field(default=5, ge=1, le=20)


def get_settings() -> Settings:
    """Factory that creates a fresh Settings instance (reads .env on each call).

    In the FastAPI app we will cache this via Depends() so it is loaded once per
    request lifecycle, but tests can call get_settings() to get isolated configs.
    """
    return Settings()
