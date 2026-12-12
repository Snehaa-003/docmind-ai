"""Structure-aware text chunking with rich source metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.parsers import ParsedDocument

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class DocumentChunk:
    """Normalized chunk ready for PostgreSQL storage and vector embedding."""

    chunk_index: int
    content: str
    token_count: int
    page_number: int | None = None
    section_title: str | None = None
    metadata: dict = field(default_factory=dict)


def estimate_token_count(text: str) -> int:
    """Fast deterministic token approximation avoiding heavy tokenizer downloads."""
    return len(_TOKEN_RE.findall(text))


def chunk_parsed_document(
    parsed: ParsedDocument,
    *,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split parsed document segments into overlapping chunks preserving location metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n```", "\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for segment in parsed.segments:
        raw_text = segment.content.strip()
        if not raw_text:
            continue

        pieces = splitter.split_text(raw_text)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            meta = {"source": filename}
            if segment.page_number is not None:
                meta["page_number"] = segment.page_number
            if segment.section_title:
                meta["section_title"] = segment.section_title

            chunks.append(
                DocumentChunk(
                    chunk_index=chunk_idx,
                    content=cleaned,
                    token_count=estimate_token_count(cleaned),
                    page_number=segment.page_number,
                    section_title=segment.section_title,
                    metadata=meta,
                )
            )
            chunk_idx += 1

    return chunks
