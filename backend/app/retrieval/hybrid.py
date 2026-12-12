"""Hybrid retriever combining FAISS dense search, BM25 lexical search, RRF, and reranking."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.logging import StageTimings, get_logger
from app.db.models import Chunk, Document, DocumentStatus
from app.providers.base import BaseEmbeddingProvider
from app.retrieval.bm25_store import WorkspaceBM25Store
from app.retrieval.faiss_store import WorkspaceFAISSStore
from app.retrieval.reranker.base import BaseReranker, RerankCandidate

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """Hydrated and reranked chunk ready for prompt grounding and citations."""

    chunk_id: int
    document_id: uuid.UUID
    filename: str
    content: str
    page_number: int | None
    section_title: str | None
    score: float
    rrf_score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_citation_dict(self, rank: int) -> dict:
        excerpt = self.content[:280].strip()
        if len(self.content) > 280:
            excerpt += "..."
        return {
            "rank": rank,
            "chunk_id": self.chunk_id,
            "document_id": str(self.document_id),
            "filename": self.filename,
            "page_number": self.page_number,
            "section_title": self.section_title,
            "score": round(self.score, 4),
            "rrf_score": round(self.rrf_score, 6),
            "excerpt": excerpt,
        }


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    *,
    k0: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked (chunk_id, score) lists via Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for results in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(results, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k0 + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Orchestrates FAISS + BM25 -> RRF -> PostgreSQL hydration -> BaseReranker."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: BaseEmbeddingProvider,
        faiss_store: WorkspaceFAISSStore,
        bm25_store: WorkspaceBM25Store,
        reranker: BaseReranker,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._faiss = faiss_store
        self._bm25 = bm25_store
        self._reranker = reranker

    async def _resolve_allowed_ids(
        self,
        db: AsyncSession,
        workspace_id: uuid.UUID,
        document_ids: list[uuid.UUID] | None,
    ) -> set[int] | None:
        if not document_ids:
            return None
        stmt = (
            select(Chunk.id)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Chunk.workspace_id == workspace_id,
                Chunk.document_id.in_(document_ids),
                Document.status == DocumentStatus.READY.value,
            )
        )
        rows = (await db.execute(stmt)).scalars().all()
        return {int(cid) for cid in rows}

    async def retrieve(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        timings: StageTimings | None = None,
    ) -> list[RetrievedChunk]:
        """Run hybrid retrieval + reranking within a single workspace."""
        timer = timings or StageTimings()
        final_top_k = top_k or self._settings.reranker_top_k

        allowed_ids = await self._resolve_allowed_ids(db, workspace_id, document_ids)
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        with timer.track("embed"):
            query_vector = await self._embeddings.embed_query(query)

        async def _run_faiss() -> list[tuple[int, float]]:
            with timer.track("faiss"):
                return await self._faiss.search(
                    workspace_id,
                    query_vector,
                    top_k=self._settings.retrieval_faiss_top_k,
                    allowed_ids=allowed_ids,
                )

        async def _run_bm25() -> list[tuple[int, float]]:
            with timer.track("bm25"):
                return await self._bm25.search(
                    db,
                    workspace_id,
                    query,
                    top_k=self._settings.retrieval_bm25_top_k,
                    allowed_ids=allowed_ids,
                )

        faiss_hits, bm25_hits = await asyncio.gather(_run_faiss(), _run_bm25())
        if not faiss_hits and not bm25_hits:
            return []

        with timer.track("fusion"):
            fused = reciprocal_rank_fusion(
                [faiss_hits, bm25_hits],
                k0=self._settings.retrieval_rrf_k,
            )

        candidate_limit = max(final_top_k * 3, 15)
        top_fused = fused[:candidate_limit]
        fused_ids = [cid for cid, _ in top_fused]
        rrf_map = dict(top_fused)
        dense_map = dict(faiss_hits)
        bm25_map = dict(bm25_hits)

        stmt = (
            select(Chunk, Document.filename)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Chunk.workspace_id == workspace_id,
                Chunk.id.in_(fused_ids),
                Document.status == DocumentStatus.READY.value,
            )
        )
        rows = (await db.execute(stmt)).all()
        row_by_id: dict[int, tuple[Chunk, str]] = {int(c.id): (c, fname) for c, fname in rows}

        candidates: list[RerankCandidate] = []
        for cid in fused_ids:
            if cid not in row_by_id:
                continue
            chunk_obj, _ = row_by_id[cid]
            candidates.append(
                RerankCandidate(
                    chunk_id=cid,
                    content=chunk_obj.content,
                    rrf_score=rrf_map[cid],
                    metadata=chunk_obj.metadata_json,
                )
            )

        if not candidates:
            return []

        with timer.track("rerank"):
            reranked = await self._reranker.rerank(
                query,
                candidates,
                top_k=final_top_k,
                min_score=self._settings.reranker_min_score,
            )

        results: list[RetrievedChunk] = []
        for item in reranked:
            chunk_obj, fname = row_by_id[item.chunk_id]
            results.append(
                RetrievedChunk(
                    chunk_id=int(chunk_obj.id),
                    document_id=chunk_obj.document_id,
                    filename=fname,
                    content=chunk_obj.content,
                    page_number=chunk_obj.page_number,
                    section_title=chunk_obj.section_title,
                    score=item.score,
                    rrf_score=item.rrf_score,
                    dense_score=dense_map.get(item.chunk_id),
                    bm25_score=bm25_map.get(item.chunk_id),
                    metadata=chunk_obj.metadata_json,
                )
            )

        logger.debug(
            "hybrid_retrieval_complete",
            workspace_id=str(workspace_id),
            faiss_hits=len(faiss_hits),
            bm25_hits=len(bm25_hits),
            fused_candidates=len(candidates),
            reranked_hits=len(results),
        )
        return results
