"""End-to-end document ingestion and deletion pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, ValidationError
from app.core.logging import StageTimings, get_logger
from app.db.models import Chunk, Document, DocumentStatus
from app.ingestion.chunker import chunk_parsed_document
from app.ingestion.parsers import (
    ALLOWED_EXTENSIONS,
    parse_document,
    validate_upload_filename,
)
from app.providers.base import BaseEmbeddingProvider
from app.retrieval.faiss_store import WorkspaceFAISSStore

logger = get_logger(__name__)

EMBED_BATCH_SIZE = 64


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IngestionPipeline:
    """Coordinates file validation, chunking, embedding, PostgreSQL persistence, and FAISS."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: BaseEmbeddingProvider,
        faiss_store: WorkspaceFAISSStore,
        on_workspace_changed: Callable[[uuid.UUID], Awaitable[None]] | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._faiss = faiss_store
        self._on_workspace_changed = on_workspace_changed

    async def stage_upload(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        filename: str,
        content_type: str | None,
        raw_bytes: bytes,
    ) -> Document:
        """Validate upload, check workspace deduplication, store file, and create pending row."""
        clean_name, ext = validate_upload_filename(filename)

        if not raw_bytes:
            raise ValidationError("Uploaded file is empty.")
        if len(raw_bytes) > self._settings.max_upload_size_bytes:
            raise ValidationError(
                f"File exceeds maximum size of {self._settings.max_upload_size_mb} MB."
            )

        detected_mime = (content_type or "").split(";")[0].strip().lower()
        guessed_mime = (mimetypes.guess_type(clean_name)[0] or "application/octet-stream").lower()
        allowed_mimes = ALLOWED_EXTENSIONS[ext]
        effective_mime = detected_mime or guessed_mime
        if (
            detected_mime
            and detected_mime not in allowed_mimes
            and guessed_mime not in allowed_mimes
        ):
            raise ValidationError(
                f"Content type '{detected_mime}' does not match extension '{ext}'."
            )

        sha256 = compute_sha256(raw_bytes)
        dup_stmt = select(Document).where(
            Document.workspace_id == workspace_id,
            Document.sha256_hash == sha256,
        )
        existing = (await db.execute(dup_stmt)).scalar_one_or_none()
        if existing is not None:
            raise ConflictError(
                f"Document '{existing.filename}' with identical content "
                "already exists in workspace."
            )

        doc_id = uuid.uuid4()
        ws_upload_dir = self._settings.uploads_dir / str(workspace_id)
        ws_upload_dir.mkdir(parents=True, exist_ok=True)
        # Store by UUID on disk so user-controlled filenames can never traverse paths.
        disk_path = ws_upload_dir / f"{doc_id}{ext}"
        await asyncio.to_thread(disk_path.write_bytes, raw_bytes)

        document = Document(
            id=doc_id,
            workspace_id=workspace_id,
            filename=clean_name,
            mime_type=effective_mime,
            file_size_bytes=len(raw_bytes),
            sha256_hash=sha256,
            storage_path=str(disk_path),
            status=DocumentStatus.PENDING.value,
            chunk_count=0,
        )
        db.add(document)
        await db.commit()
        await db.refresh(document)

        logger.info(
            "document_staged",
            workspace_id=str(workspace_id),
            document_id=str(document.id),
            filename=clean_name,
            size_bytes=len(raw_bytes),
        )
        return document

    async def process_document(self, db: AsyncSession, document_id: uuid.UUID) -> Document:
        """Parse, chunk, embed, persist chunks in PostgreSQL, and index in FAISS."""
        timings = StageTimings()
        doc = (
            await db.execute(select(Document).where(Document.id == document_id))
        ).scalar_one_or_none()
        if doc is None:
            raise NotFoundError(f"Document {document_id} not found.")

        doc.status = DocumentStatus.PROCESSING.value
        doc.error_message = None
        await db.commit()

        inserted_chunk_ids: list[int] = []
        try:
            file_path = Path(doc.storage_path)
            with timings.track("parse"):
                parsed = await asyncio.to_thread(parse_document, file_path)

            with timings.track("chunk"):
                chunks = chunk_parsed_document(
                    parsed,
                    filename=doc.filename,
                    chunk_size=self._settings.chunk_size,
                    chunk_overlap=self._settings.chunk_overlap,
                )

            if not chunks:
                raise ValidationError("No extractable text found in uploaded document.")

            with timings.track("embed"):
                vectors: list[list[float]] = []
                texts = [c.content for c in chunks]
                for idx in range(0, len(texts), EMBED_BATCH_SIZE):
                    batch = texts[idx : idx + EMBED_BATCH_SIZE]
                    batch_vecs = await self._embeddings.embed_documents(batch)
                    vectors.extend(batch_vecs)

            if len(vectors) != len(chunks):
                raise ValidationError(
                    f"Embedding count mismatch: got {len(vectors)} for {len(chunks)} chunks."
                )

            with timings.track("db_persist"):
                orm_chunks = [
                    Chunk(
                        workspace_id=doc.workspace_id,
                        document_id=doc.id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        token_count=c.token_count,
                        page_number=c.page_number,
                        section_title=c.section_title,
                        metadata_json=c.metadata,
                    )
                    for c in chunks
                ]
                db.add_all(orm_chunks)
                await db.flush()
                inserted_chunk_ids = [c.id for c in orm_chunks]

            with timings.track("faiss_index"):
                await self._faiss.add_vectors(doc.workspace_id, inserted_chunk_ids, vectors)

            doc.page_count = parsed.page_count
            doc.chunk_count = len(orm_chunks)
            doc.status = DocumentStatus.READY.value
            await db.commit()
            await db.refresh(doc)

            if self._on_workspace_changed is not None:
                await self._on_workspace_changed(doc.workspace_id)

            logger.info(
                "document_ingested",
                workspace_id=str(doc.workspace_id),
                document_id=str(doc.id),
                filename=doc.filename,
                chunk_count=doc.chunk_count,
                timings_ms=timings.to_dict(),
            )
            return doc

        except Exception as exc:
            await db.rollback()
            if inserted_chunk_ids:
                try:
                    await self._faiss.remove_ids(doc.workspace_id, inserted_chunk_ids)
                except Exception:
                    logger.exception("faiss_rollback_failed", document_id=str(doc.id))

            failed_doc = (
                await db.execute(select(Document).where(Document.id == document_id))
            ).scalar_one_or_none()
            if failed_doc is not None:
                failed_doc.status = DocumentStatus.FAILED.value
                failed_doc.error_message = str(exc)[:1000]
                await db.commit()
                await db.refresh(failed_doc)

            logger.warning(
                "document_ingestion_failed",
                workspace_id=str(doc.workspace_id),
                document_id=str(doc.id),
                error=str(exc),
                timings_ms=timings.to_dict(),
            )
            raise

    async def delete_document(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> None:
        """Delete a document's vectors from FAISS, file from disk, and rows from PostgreSQL."""
        doc = (
            await db.execute(
                select(Document).where(
                    Document.id == document_id,
                    Document.workspace_id == workspace_id,
                )
            )
        ).scalar_one_or_none()
        if doc is None:
            raise NotFoundError(f"Document {document_id} not found in workspace {workspace_id}.")

        chunk_ids = list(
            (
                await db.execute(
                    select(Chunk.id).where(
                        Chunk.document_id == document_id,
                        Chunk.workspace_id == workspace_id,
                    )
                )
            ).scalars()
        )

        if chunk_ids:
            await self._faiss.remove_ids(workspace_id, chunk_ids)

        storage_path = Path(doc.storage_path)
        if storage_path.exists():
            await asyncio.to_thread(storage_path.unlink)

        await db.delete(doc)
        await db.commit()

        if self._on_workspace_changed is not None:
            await self._on_workspace_changed(workspace_id)

        logger.info(
            "document_deleted",
            workspace_id=str(workspace_id),
            document_id=str(document_id),
            removed_vectors=len(chunk_ids),
        )
