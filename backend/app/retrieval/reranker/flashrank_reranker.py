"""Lightweight CPU-friendly FlashRank cross-encoder reranker."""

from __future__ import annotations

import asyncio
from pathlib import Path

from flashrank import Ranker, RerankRequest

from app.core.logging import get_logger
from app.retrieval.reranker.base import RerankCandidate, RerankedResult

logger = get_logger(__name__)


class FlashRankReranker:
    """FlashRank implementation of BaseReranker running via ONNX on CPU."""

    def __init__(
        self,
        *,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._ranker: Ranker | None = None
        self._load_lock = asyncio.Lock()

    def _get_or_init_ranker_sync(self) -> Ranker:
        if self._ranker is None:
            kwargs: dict = {"model_name": self.model_name}
            if self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(self._cache_dir)
            self._ranker = Ranker(**kwargs)
            logger.info("flashrank_loaded", model_name=self.model_name)
        return self._ranker

    async def warmup(self) -> None:
        """Preload the ONNX cross-encoder during FastAPI lifespan startup."""
        async with self._load_lock:
            await asyncio.to_thread(self._get_or_init_ranker_sync)

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RerankedResult]:
        if not candidates or top_k <= 0:
            return []

        async with self._load_lock:
            ranker = await asyncio.to_thread(self._get_or_init_ranker_sync)

        passages = [{"id": c.chunk_id, "text": c.content} for c in candidates]
        rrf_by_id = {c.chunk_id: c.rrf_score for c in candidates}

        def _score() -> list[dict]:
            request = RerankRequest(query=query, passages=passages)
            return ranker.rerank(request)

        raw_results = await asyncio.to_thread(_score)

        filtered: list[RerankedResult] = []
        for item in raw_results:
            cid = int(item["id"])
            score = float(item["score"])
            if score < min_score:
                continue
            filtered.append(
                RerankedResult(
                    chunk_id=cid,
                    score=score,
                    rrf_score=rrf_by_id.get(cid, 0.0),
                )
            )
            if len(filtered) >= top_k:
                break

        return filtered
