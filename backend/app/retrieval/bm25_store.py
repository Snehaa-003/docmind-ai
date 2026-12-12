"""Workspace-scoped BM25 lexical search backed by PostgreSQL chunks."""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.models import Chunk

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenizer suitable for prose and code."""
    return _TOKEN_PATTERN.findall(text.lower())


def _build_bm25_sync(tokenized_corpus: list[list[str]]) -> BM25Okapi:
    bm25 = BM25Okapi(tokenized_corpus)
    # Lucene-style IDF smoothing prevents IDF <= 0 on small corpora (e.g., 1-2 chunks).
    n = len(tokenized_corpus)
    df: dict[str, int] = {}
    for doc_tokens in tokenized_corpus:
        for token in set(doc_tokens):
            df[token] = df.get(token, 0) + 1
    bm25.idf = {
        word: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
        for word, freq in df.items()
    }
    return bm25


@dataclass
class _WorkspaceBM25Cache:
    chunk_ids: list[int]
    bm25: BM25Okapi


class WorkspaceBM25Store:
    """Maintains lazy per-workspace BM25Okapi indexes built from PostgreSQL chunks."""

    def __init__(self) -> None:
        self._caches: dict[uuid.UUID, _WorkspaceBM25Cache] = {}
        self._locks: dict[uuid.UUID, asyncio.Lock] = {}

    def _lock_for(self, workspace_id: uuid.UUID) -> asyncio.Lock:
        lock = self._locks.get(workspace_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[workspace_id] = lock
        return lock

    async def invalidate(self, workspace_id: uuid.UUID) -> None:
        """Invalidate cached BM25 index so next query reloads from PostgreSQL."""
        async with self._lock_for(workspace_id):
            self._caches.pop(workspace_id, None)

    async def _ensure_loaded(
        self,
        db: AsyncSession,
        workspace_id: uuid.UUID,
    ) -> _WorkspaceBM25Cache | None:
        cached = self._caches.get(workspace_id)
        if cached is not None:
            return cached

        rows = (
            await db.execute(
                select(Chunk.id, Chunk.content)
                .where(Chunk.workspace_id == workspace_id)
                .order_by(Chunk.id.asc())
            )
        ).all()

        if not rows:
            return None

        chunk_ids = [int(r.id) for r in rows]
        tokenized_corpus = await asyncio.to_thread(
            lambda: [tokenize_for_bm25(r.content) for r in rows]
        )
        # Guard against all-empty tokenized documents
        if not any(tokenized_corpus):
            return None

        bm25 = await asyncio.to_thread(_build_bm25_sync, tokenized_corpus)
        cache = _WorkspaceBM25Cache(chunk_ids=chunk_ids, bm25=bm25)
        self._caches[workspace_id] = cache
        logger.debug(
            "bm25_index_built",
            workspace_id=str(workspace_id),
            chunk_count=len(chunk_ids),
        )
        return cache

    async def search(
        self,
        db: AsyncSession,
        workspace_id: uuid.UUID,
        query: str,
        top_k: int = 20,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return top_k (chunk_id, bm25_score) pairs matching query tokens."""
        if top_k <= 0:
            return []
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []

        async with self._lock_for(workspace_id):
            cache = await self._ensure_loaded(db, workspace_id)
            if cache is None:
                return []

            scores = await asyncio.to_thread(cache.bm25.get_scores, tokens)

        scored: list[tuple[int, float]] = []
        for cid, raw_score in zip(cache.chunk_ids, scores, strict=True):
            score = float(raw_score)
            if score <= 0.0:
                continue
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            scored.append((cid, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
