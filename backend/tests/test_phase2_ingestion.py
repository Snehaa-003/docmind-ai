"""Phase 2 verification tests: multi-format parsing, chunking, FAISS IndexIDMap2, and pipeline."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument
from sqlalchemy import select

from app.core.auth import ensure_default_user
from app.core.config import Settings
from app.core.exceptions import ConflictError, ValidationError
from app.db.base import Base
from app.db.models import Chunk, Document, DocumentStatus, Workspace
from app.db.session import dispose_db, get_session_factory, init_db
from app.ingestion.chunker import chunk_parsed_document
from app.ingestion.parsers import parse_document, validate_upload_filename
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.faiss_store import WorkspaceFAISSStore


class FakeEmbeddingProvider:
    """Deterministic unit-test embedding provider (no network calls)."""

    provider_name = "fake"
    model_name = "fake-embed"
    dimension = 8

    def _vec_for(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((b / 255.0) * 2.0 - 1.0) for b in digest[: self.dimension]]
        # Bias dimension 0/1/2 based on keywords so semantic tests are predictable
        lower = text.lower()
        if "merge sort" in lower:
            raw[0] += 3.0
        if "sliding window" in lower:
            raw[1] += 3.0
        if "postgresql" in lower:
            raw[2] += 3.0
        return raw

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec_for(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec_for(text)


def test_parsers_pdf_docx_md_txt(tmp_path: Path) -> None:
    # 1. UTF-8 TXT with arrows
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Merge sort → O(n log n)\nLine two.", encoding="utf-8")
    parsed_txt = parse_document(txt_file)
    assert len(parsed_txt.segments) == 1
    assert "→" in parsed_txt.segments[0].content

    # 2. Markdown with sections & code block
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Intro\nOverview text.\n\n## Code\n```python\n# not a heading\nprint(1)\n```\n",
        encoding="utf-8",
    )
    parsed_md = parse_document(md_file)
    assert [s.section_title for s in parsed_md.segments] == ["Intro", "Code"]
    assert "# not a heading" in parsed_md.segments[1].content

    # 3. DOCX with heading + paragraph + table
    docx_file = tmp_path / "spec.docx"
    d = DocxDocument()
    d.add_heading("Architecture", level=1)
    d.add_paragraph("DocMind uses PostgreSQL as source of truth.")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Store"
    table.rows[0].cells[1].text = "FAISS"
    d.save(str(docx_file))
    parsed_docx = parse_document(docx_file)
    assert parsed_docx.segments[0].section_title == "Architecture"
    assert "Store | FAISS" in parsed_docx.segments[0].content

    # 4. Multi-page PDF
    pdf_file = tmp_path / "manual.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Page one covers FAISS IndexIDMap2.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Page two covers FlashRank reranking.")
    pdf.save(str(pdf_file))
    pdf.close()

    parsed_pdf = parse_document(pdf_file)
    assert parsed_pdf.page_count == 2
    assert [s.page_number for s in parsed_pdf.segments] == [1, 2]

    chunks = chunk_parsed_document(
        parsed_pdf, filename="manual.pdf", chunk_size=200, chunk_overlap=20
    )
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].metadata["source"] == "manual.pdf"


def test_validate_upload_filename_rejects_traversal_and_bad_ext() -> None:
    clean, ext = validate_upload_filename("../../etc/notes.TXT")
    assert clean == "notes.TXT"
    assert ext == ".txt"

    with pytest.raises(ValidationError):
        validate_upload_filename("payload.exe")


async def test_faiss_store_idmap2_upsert_filter_and_delete(tmp_path: Path) -> None:
    store = WorkspaceFAISSStore(indexes_dir=tmp_path / "indexes", dimension=4)
    ws_id = uuid.uuid4()

    await store.add_vectors(
        ws_id,
        chunk_ids=[101, 102, 103],
        vectors=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
        ],
    )
    assert await store.count(ws_id) == 3

    # Verify no .pkl file is created
    ws_dir = (tmp_path / "indexes" / str(ws_id))
    assert (ws_dir / "index.faiss").exists()
    assert not list(ws_dir.glob("*.pkl"))

    # Unfiltered search
    hits = await store.search(ws_id, [1.0, 0.0, 0.0, 0.0], top_k=2)
    assert [cid for cid, _ in hits] == [101, 103]

    # Filtered search using IDSelectorBatch
    filtered_hits = await store.search(
        ws_id, [1.0, 0.0, 0.0, 0.0], top_k=2, allowed_ids={102, 103}
    )
    assert [cid for cid, _ in filtered_hits] == [103, 102]

    # Delete vector 101 and reload from disk to verify persistence
    removed = await store.remove_ids(ws_id, [101])
    assert removed == 1
    reloaded = WorkspaceFAISSStore(indexes_dir=tmp_path / "indexes", dimension=4)
    assert await reloaded.count(ws_id) == 2
    hits_after = await reloaded.search(ws_id, [1.0, 0.0, 0.0, 0.0], top_k=2)
    assert 101 not in [cid for cid, _ in hits_after]


async def test_ingestion_pipeline_stage_process_dedupe_and_delete(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'ingest.db').as_posix()}",
        data_dir=tmp_path / "data",
        embedding_dim=8,
        chunk_size=120,
        chunk_overlap=20,
    )
    cfg.ensure_directories()
    engine = init_db(cfg)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    invalidated: list[uuid.UUID] = []

    async def on_change(ws_id: uuid.UUID) -> None:
        invalidated.append(ws_id)

    faiss_store = WorkspaceFAISSStore(cfg.indexes_dir, dimension=8)
    pipeline = IngestionPipeline(
        settings=cfg,
        embedding_provider=FakeEmbeddingProvider(),
        faiss_store=faiss_store,
        on_workspace_changed=on_change,
    )

    factory = get_session_factory()
    try:
        async with factory() as db:
            user = await ensure_default_user(db, cfg)
            ws = Workspace(
                owner_id=user.id,
                name="Test WS",
                slug="test-ws",
                embedding_model="fake-embed",
                embedding_dim=8,
            )
            db.add(ws)
            await db.commit()
            await db.refresh(ws)

            content = (
                b"Merge sort splits the array into halves and merges them.\n\n"
                b"Sliding window tracks character frequency in O(n) time."
            )

            doc = await pipeline.stage_upload(
                db,
                workspace_id=ws.id,
                filename="dsa.txt",
                content_type="text/plain",
                raw_bytes=content,
            )
            assert doc.status == DocumentStatus.PENDING.value

            # Duplicate upload in same workspace must raise ConflictError
            with pytest.raises(ConflictError):
                await pipeline.stage_upload(
                    db,
                    workspace_id=ws.id,
                    filename="dsa_copy.txt",
                    content_type="text/plain",
                    raw_bytes=content,
                )

            processed = await pipeline.process_document(db, doc.id)
            assert processed.status == DocumentStatus.READY.value
            assert processed.chunk_count >= 1
            assert await faiss_store.count(ws.id) == processed.chunk_count
            assert invalidated == [ws.id]

            # Delete document removes PostgreSQL chunks, file, and FAISS vectors
            stored_path = Path(processed.storage_path)
            assert stored_path.exists()
            await pipeline.delete_document(db, workspace_id=ws.id, document_id=doc.id)

            remaining_docs = (await db.execute(select(Document))).scalars().all()
            remaining_chunks = (await db.execute(select(Chunk))).scalars().all()
            assert remaining_docs == []
            assert remaining_chunks == []
            assert not stored_path.exists()
            assert await faiss_store.count(ws.id) == 0
            assert invalidated == [ws.id, ws.id]
    finally:
        await dispose_db()
