"""Workspace-scoped FAISS IndexIDMap2 store (zero pickle, PostgreSQL-backed metadata)."""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from pathlib import Path

import faiss
import numpy as np

from app.core.exceptions import ValidationError
from app.core.logging import get_logger

logger = get_logger(__name__)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 matrix rows so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class WorkspaceFAISSStore:
    """
    Manages FAISS IndexIDMap2(IndexFlatIP) indexes keyed by PostgreSQL chunks.id.

    Vectors are L2-normalized before insertion and query, yielding exact cosine
    similarity via inner product. Indexes are saved strictly as binary `.faiss`
    files using FAISS's native writer—never Python pickle.
    """

    def __init__(self, indexes_dir: Path, dimension: int) -> None:
        self._indexes_dir = indexes_dir
        self._dimension = dimension
        self._locks: dict[uuid.UUID, asyncio.Lock] = {}
        self._cache: dict[uuid.UUID, faiss.IndexIDMap2] = {}

    def _lock_for(self, workspace_id: uuid.UUID) -> asyncio.Lock:
        lock = self._locks.get(workspace_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[workspace_id] = lock
        return lock

    def index_path(self, workspace_id: uuid.UUID) -> Path:
        return self._indexes_dir / str(workspace_id) / "index.faiss"

    def _create_empty_index(self) -> faiss.IndexIDMap2:
        base_index = faiss.IndexFlatIP(self._dimension)
        return faiss.IndexIDMap2(base_index)

    def _load_or_create_sync(self, workspace_id: uuid.UUID) -> faiss.IndexIDMap2:
        cached = self._cache.get(workspace_id)
        if cached is not None:
            return cached

        path = self.index_path(workspace_id)
        if path.exists():
            index = faiss.read_index(str(path))
            if not isinstance(index, faiss.IndexIDMap2):
                raise ValidationError(
                    f"Corrupted or incompatible FAISS index type for workspace {workspace_id}."
                )
            if index.d != self._dimension:
                raise ValidationError(
                    f"FAISS dimension mismatch: expected {self._dimension}, found {index.d}."
                )
        else:
            index = self._create_empty_index()

        self._cache[workspace_id] = index
        return index

    def _save_sync(self, workspace_id: uuid.UUID, index: faiss.IndexIDMap2) -> None:
        path = self.index_path(workspace_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".faiss.tmp")
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, path)

    async def count(self, workspace_id: uuid.UUID) -> int:
        async with self._lock_for(workspace_id):
            index = await asyncio.to_thread(self._load_or_create_sync, workspace_id)
            return int(index.ntotal)

    async def add_vectors(
        self,
        workspace_id: uuid.UUID,
        chunk_ids: list[int],
        vectors: list[list[float]],
    ) -> None:
        """Add or replace vectors keyed by PostgreSQL chunk IDs."""
        if not chunk_ids:
            return
        if len(chunk_ids) != len(vectors):
            raise ValidationError("chunk_ids and vectors must have the same length.")

        normed = _l2_normalize(np.asarray(vectors, dtype=np.float32))
        if normed.shape[1] != self._dimension:
            raise ValidationError(
                f"Embedding dimension mismatch: expected {self._dimension}, got {normed.shape[1]}."
            )
        ids_arr = np.asarray(chunk_ids, dtype=np.int64)

        def _write() -> int:
            index = self._load_or_create_sync(workspace_id)
            # Remove any stale entries for the same IDs to make upserts idempotent.
            if index.ntotal > 0:
                index.remove_ids(ids_arr)
            index.add_with_ids(normed, ids_arr)
            self._save_sync(workspace_id, index)
            return int(index.ntotal)

        async with self._lock_for(workspace_id):
            total = await asyncio.to_thread(_write)
            logger.debug(
                "faiss_vectors_added",
                workspace_id=str(workspace_id),
                added=len(chunk_ids),
                ntotal=total,
            )

    async def remove_ids(self, workspace_id: uuid.UUID, chunk_ids: list[int]) -> int:
        """Delete vectors by PostgreSQL chunk IDs without rebuilding the full index."""
        if not chunk_ids:
            return 0
        ids_arr = np.asarray(chunk_ids, dtype=np.int64)

        def _delete() -> int:
            index = self._load_or_create_sync(workspace_id)
            if index.ntotal == 0:
                return 0
            removed = int(index.remove_ids(ids_arr))
            self._save_sync(workspace_id, index)
            return removed

        async with self._lock_for(workspace_id):
            removed = await asyncio.to_thread(_delete)
            logger.debug(
                "faiss_vectors_removed",
                workspace_id=str(workspace_id),
                requested=len(chunk_ids),
                removed=removed,
            )
            return removed

    async def search(
        self,
        workspace_id: uuid.UUID,
        query_vector: list[float],
        top_k: int = 20,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """
        Return top_k (chunk_id, cosine_similarity) pairs.

        When allowed_ids is specified (e.g., document filter), restricts search
        using FAISS IDSelectorBatch so filtered queries still return up to top_k
        matching chunks.
        """
        if top_k <= 0:
            return []
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        q_vec = _l2_normalize(np.asarray(query_vector, dtype=np.float32))
        if q_vec.shape[1] != self._dimension:
            raise ValidationError(
                f"Query embedding dimension mismatch: expected {self._dimension}, "
                f"got {q_vec.shape[1]}."
            )

        def _search() -> list[tuple[int, float]]:
            index = self._load_or_create_sync(workspace_id)
            if index.ntotal == 0:
                return []

            k = min(top_k, int(index.ntotal))
            if allowed_ids is not None:
                selector = faiss.IDSelectorBatch(
                    np.asarray(sorted(allowed_ids), dtype=np.int64)
                )
                params = faiss.SearchParameters(sel=selector)
                scores, ids = index.search(q_vec, k, params=params)
            else:
                scores, ids = index.search(q_vec, k)

            results: list[tuple[int, float]] = []
            for raw_id, raw_score in zip(ids[0], scores[0], strict=True):
                cid = int(raw_id)
                if cid == -1:
                    continue
                results.append((cid, float(raw_score)))
            return results

        async with self._lock_for(workspace_id):
            return await asyncio.to_thread(_search)

    async def delete_workspace_index(self, workspace_id: uuid.UUID) -> None:
        """Remove cached and on-disk FAISS index directory for a deleted workspace."""
        async with self._lock_for(workspace_id):
            self._cache.pop(workspace_id, None)
            ws_dir = self._indexes_dir / str(workspace_id)
            if ws_dir.exists():
                await asyncio.to_thread(shutil.rmtree, ws_dir)
