"""Abstract reranker interface for replaceable local or API cross-encoders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RerankCandidate:
    """Candidate chunk passed into a reranker."""

    chunk_id: int
    content: str
    rrf_score: float
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RerankedResult:
    """Reranked chunk ID with normalized relevance score."""

    chunk_id: int
    score: float
    rrf_score: float


@runtime_checkable
class BaseReranker(Protocol):
    """Contract for all reranker implementations."""

    model_name: str

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RerankedResult]:
        """Score and order candidates by relevance to query."""
        ...
