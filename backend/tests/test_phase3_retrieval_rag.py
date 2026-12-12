"""Phase 3 verification tests: BM25, RRF, FlashRank/BaseReranker, and multi-turn RAG."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

from app.core.auth import ensure_default_user
from app.core.config import Settings
from app.core.logging import TokenUsage
from app.db.base import Base
from app.db.models import Workspace
from app.db.session import dispose_db, get_session_factory, init_db
from app.generation.rag_pipeline import NO_CONTEXT_ANSWER, RAGPipeline
from app.ingestion.pipeline import IngestionPipeline
from app.providers.base import LLMConfig, LLMMessage, LLMResponse, LLMStreamChunk
from app.retrieval.bm25_store import WorkspaceBM25Store, tokenize_for_bm25
from app.retrieval.faiss_store import WorkspaceFAISSStore
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.reranker.base import BaseReranker, RerankCandidate, RerankedResult
from app.retrieval.reranker.factory import create_reranker
from tests.test_phase2_ingestion import FakeEmbeddingProvider


class FakeLLMProvider:
    provider_name = "fake"
    default_model = "fake-flash"

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        system_content = messages[0].content
        if "Rewrite the user's latest follow-up question" in system_content:
            return LLMResponse(
                content="Merge sort auxiliary space complexity",
                model=self.default_model,
                provider=self.provider_name,
                usage=TokenUsage(input_tokens=20, output_tokens=7),
            )
        return LLMResponse(
            content="Merge sort uses O(n) auxiliary space [1].",
            model=self.default_model,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=150, output_tokens=12),
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        self.calls.append(messages)
        for token in ["Merge sort ", "uses O(n) ", "space [1]."]:
            yield LLMStreamChunk(delta=token, is_final=False)
        yield LLMStreamChunk(
            delta="",
            is_final=True,
            usage=TokenUsage(input_tokens=150, output_tokens=9),
        )


class KeywordScoreReranker:
    """Deterministic local reranker for offline tests matching BaseReranker protocol."""

    model_name = "keyword-test-reranker"

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RerankedResult]:
        q_tokens = set(tokenize_for_bm25(query))
        scored: list[RerankedResult] = []
        for cand in candidates:
            c_tokens = set(tokenize_for_bm25(cand.content))
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            score = min(1.0, 0.25 + overlap) if overlap > 0 else 0.05
            if score >= min_score:
                scored.append(
                    RerankedResult(
                        chunk_id=cand.chunk_id,
                        score=score,
                        rrf_score=cand.rrf_score,
                    )
                )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


def test_reciprocal_rank_fusion_and_reranker_factory(tmp_path: Path) -> None:
    fused = reciprocal_rank_fusion(
        [
            [(10, 0.9), (20, 0.7)],
            [(20, 4.1), (30, 3.0)],
        ],
        k0=60,
    )
    # Chunk 20 appears in both lists so must rank #1
    assert fused[0][0] == 20

    reranker = create_reranker(Settings(data_dir=tmp_path / "data"))
    assert isinstance(reranker, BaseReranker)
    assert reranker.model_name == "ms-marco-MiniLM-L-12-v2"


async def test_hybrid_retrieval_bm25_document_filter_and_rag_streaming(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'rag.db').as_posix()}",
        data_dir=tmp_path / "data",
        embedding_dim=8,
        chunk_size=180,
        chunk_overlap=20,
        reranker_min_score=0.2,
    )
    cfg.ensure_directories()
    engine = init_db(cfg)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    faiss_store = WorkspaceFAISSStore(cfg.indexes_dir, dimension=8)
    bm25_store = WorkspaceBM25Store()
    emb_provider = FakeEmbeddingProvider()
    ingestion = IngestionPipeline(
        settings=cfg,
        embedding_provider=emb_provider,
        faiss_store=faiss_store,
        on_workspace_changed=bm25_store.invalidate,
    )
    retriever = HybridRetriever(
        settings=cfg,
        embedding_provider=emb_provider,
        faiss_store=faiss_store,
        bm25_store=bm25_store,
        reranker=KeywordScoreReranker(),
    )
    llm = FakeLLMProvider()
    rag = RAGPipeline(retriever=retriever, llm_provider=llm)

    factory = get_session_factory()
    try:
        async with factory() as db:
            user = await ensure_default_user(db, cfg)
            ws = Workspace(
                owner_id=user.id,
                name="Hybrid WS",
                slug="hybrid-ws",
                embedding_model="fake-embed",
                embedding_dim=8,
            )
            ws_other = Workspace(
                owner_id=user.id,
                name="Isolated WS",
                slug="isolated-ws",
                embedding_model="fake-embed",
                embedding_dim=8,
            )
            db.add_all([ws, ws_other])
            await db.commit()
            await db.refresh(ws)
            await db.refresh(ws_other)

            d1 = await ingestion.stage_upload(
                db,
                workspace_id=ws.id,
                filename="mergesort.txt",
                content_type="text/plain",
                raw_bytes=(
                    b"Merge sort uses O(n) auxiliary space and O(n log n) time complexity."
                ),
            )
            await ingestion.process_document(db, d1.id)

            d2 = await ingestion.stage_upload(
                db,
                workspace_id=ws.id,
                filename="postgres.txt",
                content_type="text/plain",
                raw_bytes=(
                    b"PostgreSQL IndexIDMap2 stores bigint chunk_id ERR_CODE_9042 cleanly."
                ),
            )
            await ingestion.process_document(db, d2.id)

            # 1. Exact keyword query (BM25 strength)
            kw_hits = await retriever.retrieve(
                db, workspace_id=ws.id, query="ERR_CODE_9042"
            )
            assert len(kw_hits) == 1
            assert kw_hits[0].document_id == d2.id
            assert kw_hits[0].bm25_score is not None

            # 2. Document filter excludes postgres.txt
            filtered_hits = await retriever.retrieve(
                db, workspace_id=ws.id, query="ERR_CODE_9042", document_ids=[d1.id]
            )
            assert filtered_hits == []

            # 3. Workspace isolation: ws_other cannot see ws documents
            isolated_res = await rag.run(
                db, workspace_id=ws_other.id, query="Merge sort space complexity"
            )
            assert isolated_res.answer == NO_CONTEXT_ANSWER
            assert isolated_res.citations == []

            # 4. Multi-turn follow-up rewrite + non-streaming RAG
            res = await rag.run(
                db,
                workspace_id=ws.id,
                query="What about its space complexity?",
                history=[
                    LLMMessage(role="user", content="Tell me about merge sort"),
                    LLMMessage(role="assistant", content="Merge sort divides and merges."),
                ],
            )
            assert res.rewritten_query == "Merge sort auxiliary space complexity"
            assert len(res.citations) == 1
            assert res.citations[0]["filename"] == "mergesort.txt"
            assert "rerank" in res.timings_ms
            assert "rewrite" in res.timings_ms
            assert res.usage.total_tokens == 162

            # 5. Streaming RAG emits citations, tokens, metrics, done
            events = []
            async for ev in rag.stream(
                db,
                workspace_id=ws.id,
                query="Merge sort space complexity",
                document_ids=[d1.id],
            ):
                events.append(ev)

            event_names = [e.event for e in events]
            assert event_names[0] == "citations"
            assert "token" in event_names
            assert event_names[-2] == "metrics"
            assert event_names[-1] == "done"
            metrics_payload = events[-2].data
            assert metrics_payload["answer"] == "Merge sort uses O(n) space [1]."
            assert "llm_ttft" in metrics_payload["timings_ms"]
            assert uuid.UUID(metrics_payload["citations"][0]["document_id"]) == d1.id
    finally:
        await dispose_db()
