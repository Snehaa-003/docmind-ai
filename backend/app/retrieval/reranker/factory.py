"""Reranker factory for replaceable reranker backends."""

from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.flashrank_reranker import FlashRankReranker


def create_reranker(settings: Settings) -> BaseReranker:
    """Instantiate the configured reranker backend."""
    provider = settings.reranker_provider.lower().strip()
    if provider == "flashrank":
        return FlashRankReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.reranker_cache_dir,
        )
    raise ValidationError(f"Unsupported reranker provider: '{settings.reranker_provider}'")
