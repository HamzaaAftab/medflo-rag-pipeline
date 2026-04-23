"""
LLM provider factory.

Creates the correct LangChain chat model based on settings.  The rest of the
application only sees ``BaseChatModel`` -- it never imports ChatNVIDIA or
ChatOpenAI directly.  Switching providers is a .env change, not a code change.

Supported providers:
    nvidia    -> ChatNVIDIA  (NVIDIA NIM / API Catalog)
    openai    -> ChatOpenAI  (OpenAI / Azure)
    anthropic -> ChatAnthropic (Claude)
"""

from __future__ import annotations

import os

import structlog
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings

logger = structlog.get_logger()

# Maps our config value to the env-var name each provider expects for its key.
_API_KEY_ENV_MAP: dict[str, str] = {
    "nvidia": "NVIDIA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def create_llm(settings: Settings) -> BaseChatModel:
    """Build a chat model from the current configuration.

    The returned object satisfies the ``BaseChatModel`` interface, so callers
    can use ``.invoke()``, ``.stream()``, ``.batch()`` regardless of provider.
    """
    provider = settings.llm_provider
    model = settings.llm_model
    temperature = settings.llm_temperature

    # Ensure the correct API key is in the environment. LangChain provider
    # packages read keys from env vars automatically.
    _set_api_key(settings, provider)

    if provider == "nvidia":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        llm = ChatNVIDIA(model=model, temperature=temperature)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model, temperature=temperature)

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=model, temperature=temperature)

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    logger.info("llm_created", provider=provider, model=model, temperature=temperature)
    return llm


def _set_api_key(settings: Settings, provider: str) -> None:
    """Place the provider's API key into os.environ so LangChain picks it up."""
    env_var = _API_KEY_ENV_MAP.get(provider)
    if not env_var:
        return

    key_value = {
        "nvidia": settings.nvidia_api_key,
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
    }.get(provider, "")

    if key_value:
        os.environ[env_var] = key_value
