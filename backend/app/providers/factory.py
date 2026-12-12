"""Provider factory registry for decoupled LLM and embedding selection."""

from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from app.providers.gemini import GeminiEmbeddingProvider, GeminiLLMProvider


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Instantiate the configured LLM provider."""
    provider = settings.llm_provider.lower().strip()
    if provider == "gemini":
        api_key = settings.google_api_key.get_secret_value() if settings.google_api_key else ""
        return GeminiLLMProvider(
            api_key=api_key,
            default_model=settings.llm_model,
            fallback_models=settings.llm_fallback_models,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_tokens,
        )
    raise ValidationError(f"Unsupported LLM provider: '{settings.llm_provider}'")


def create_embedding_provider(settings: Settings) -> BaseEmbeddingProvider:
    """Instantiate the configured embedding provider."""
    provider = settings.embedding_provider.lower().strip()
    if provider == "gemini":
        api_key = settings.google_api_key.get_secret_value() if settings.google_api_key else ""
        return GeminiEmbeddingProvider(
            api_key=api_key,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
    raise ValidationError(f"Unsupported embedding provider: '{settings.embedding_provider}'")
