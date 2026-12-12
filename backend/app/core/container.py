"""Application runtime container holding shared stores, reranker, and provider factories."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings
from app.generation.rag_pipeline import RAGPipeline
from app.ingestion.pipeline import IngestionPipeline
from app.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from app.providers.factory import create_embedding_provider, create_llm_provider
from app.retrieval.bm25_store import WorkspaceBM25Store
from app.retrieval.faiss_store import WorkspaceFAISSStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.factory import create_reranker


class AppContainer:
    """Dependency container bound to FastAPI app.state."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm_provider: BaseLLMProvider | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.settings = settings
        self.faiss_store = WorkspaceFAISSStore(
            indexes_dir=settings.indexes_dir,
            dimension=settings.embedding_dim,
        )
        self.bm25_store = WorkspaceBM25Store()
        self.reranker: BaseReranker = reranker or create_reranker(settings)
        self._llm_provider = llm_provider
        self._embedding_provider = embedding_provider

    def get_llm_provider(self) -> BaseLLMProvider:
        if self._llm_provider is None:
            self._llm_provider = create_llm_provider(self.settings)
        return self._llm_provider

    def get_embedding_provider(self) -> BaseEmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = create_embedding_provider(self.settings)
        return self._embedding_provider

    def get_ingestion_pipeline(self) -> IngestionPipeline:
        return IngestionPipeline(
            settings=self.settings,
            embedding_provider=self.get_embedding_provider(),
            faiss_store=self.faiss_store,
            on_workspace_changed=self.bm25_store.invalidate,
        )

    def get_rag_pipeline(self) -> RAGPipeline:
        retriever = HybridRetriever(
            settings=self.settings,
            embedding_provider=self.get_embedding_provider(),
            faiss_store=self.faiss_store,
            bm25_store=self.bm25_store,
            reranker=self.reranker,
        )
        return RAGPipeline(
            retriever=retriever,
            llm_provider=self.get_llm_provider(),
        )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the app's runtime container."""
    return request.app.state.container
