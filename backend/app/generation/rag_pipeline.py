"""End-to-end deterministic RAG pipeline with streaming and telemetry."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import StageTimings, TokenUsage, get_logger
from app.generation.prompts import build_rag_messages
from app.generation.rewriter import condense_query
from app.providers.base import BaseLLMProvider, LLMConfig, LLMMessage
from app.retrieval.hybrid import HybridRetriever, RetrievedChunk

logger = get_logger(__name__)

NO_CONTEXT_ANSWER = (
    "I could not find relevant information in the selected workspace documents to "
    "answer that question. Try uploading relevant files or widening your document selection."
)


@dataclass(frozen=True)
class RAGResult:
    """Complete non-streaming RAG response with citations and performance telemetry."""

    answer: str
    rewritten_query: str
    citations: list[dict]
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float]
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True)
class RAGStreamEvent:
    """Typed streaming event yielded during SSE RAG generation."""

    event: str  # "citations" | "token" | "metrics" | "done"
    data: dict


class RAGPipeline:
    """Deterministic multi-turn hybrid RAG pipeline."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        llm_provider: BaseLLMProvider,
    ) -> None:
        self._retriever = retriever
        self._llm = llm_provider

    async def _prepare_context(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        query: str,
        history: list[LLMMessage],
        document_ids: list[uuid.UUID] | None,
        top_k: int | None,
        timings: StageTimings,
    ) -> tuple[str, list[RetrievedChunk], list[dict]]:
        if history:
            with timings.track("rewrite"):
                effective_query = await condense_query(
                    self._llm, query=query, history=history
                )
        else:
            effective_query = query

        chunks = await self._retriever.retrieve(
            db,
            workspace_id=workspace_id,
            query=effective_query,
            document_ids=document_ids,
            top_k=top_k,
            timings=timings,
        )
        citations = [c.to_citation_dict(rank=i) for i, c in enumerate(chunks, start=1)]
        return effective_query, chunks, citations

    async def run(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        query: str,
        history: list[LLMMessage] | None = None,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        """Execute full retrieval + generation non-streaming."""
        timings = StageTimings()
        hist = history or []
        effective_query, chunks, citations = await self._prepare_context(
            db,
            workspace_id=workspace_id,
            query=query,
            history=hist,
            document_ids=document_ids,
            top_k=top_k,
            timings=timings,
        )

        if not chunks:
            return RAGResult(
                answer=NO_CONTEXT_ANSWER,
                rewritten_query=effective_query,
                citations=[],
                chunks=[],
                timings_ms=timings.to_dict(),
                usage=TokenUsage(),
            )

        messages = build_rag_messages(query=query, chunks=chunks, history=hist)
        with timings.track("llm_total"):
            llm_resp = await self._llm.generate(
                messages,
                config=LLMConfig(model=self._llm.default_model),
            )

        metrics = timings.to_dict()
        logger.info(
            "rag_run_complete",
            workspace_id=str(workspace_id),
            citations=len(citations),
            timings_ms=metrics,
            tokens=llm_resp.usage.to_dict(),
        )
        return RAGResult(
            answer=llm_resp.content,
            rewritten_query=effective_query,
            citations=citations,
            chunks=chunks,
            timings_ms=metrics,
            usage=llm_resp.usage,
        )

    async def stream(
        self,
        db: AsyncSession,
        *,
        workspace_id: uuid.UUID,
        query: str,
        history: list[LLMMessage] | None = None,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[RAGStreamEvent]:
        """Stream citations, incremental answer tokens, and final performance metrics."""
        timings = StageTimings()
        hist = history or []
        effective_query, chunks, citations = await self._prepare_context(
            db,
            workspace_id=workspace_id,
            query=query,
            history=hist,
            document_ids=document_ids,
            top_k=top_k,
            timings=timings,
        )

        yield RAGStreamEvent(
            event="citations",
            data={
                "rewritten_query": effective_query,
                "citations": citations,
            },
        )

        if not chunks:
            yield RAGStreamEvent(event="token", data={"delta": NO_CONTEXT_ANSWER})
            metrics = timings.to_dict()
            yield RAGStreamEvent(
                event="metrics",
                data={
                    "timings_ms": metrics,
                    "tokens": TokenUsage().to_dict(),
                    "answer": NO_CONTEXT_ANSWER,
                    "rewritten_query": effective_query,
                    "citations": [],
                },
            )
            yield RAGStreamEvent(event="done", data={"status": "completed"})
            return

        messages = build_rag_messages(query=query, chunks=chunks, history=hist)
        llm_start = time.perf_counter()
        first_token_recorded = False
        collected: list[str] = []
        usage = TokenUsage()

        async for chunk in self._llm.stream(messages):
            if chunk.delta:
                if not first_token_recorded:
                    timings.record("llm_ttft", (time.perf_counter() - llm_start) * 1000.0)
                    first_token_recorded = True
                collected.append(chunk.delta)
                yield RAGStreamEvent(event="token", data={"delta": chunk.delta})
            if chunk.is_final and chunk.usage is not None:
                usage = chunk.usage

        timings.record("llm_total", (time.perf_counter() - llm_start) * 1000.0)
        full_answer = "".join(collected).strip()
        metrics = timings.to_dict()

        logger.info(
            "rag_stream_complete",
            workspace_id=str(workspace_id),
            citations=len(citations),
            timings_ms=metrics,
            tokens=usage.to_dict(),
        )
        yield RAGStreamEvent(
            event="metrics",
            data={
                "timings_ms": metrics,
                "tokens": usage.to_dict(),
                "answer": full_answer,
                "rewritten_query": effective_query,
                "citations": citations,
            },
        )
        yield RAGStreamEvent(event="done", data={"status": "completed"})
