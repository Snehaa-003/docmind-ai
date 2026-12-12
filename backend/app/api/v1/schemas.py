"""Pydantic v2 request and response schemas for API v1."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    slug: str | None = Field(default=None, min_length=1, max_length=140)


class WorkspaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    owner_id: uuid.UUID
    name: str
    slug: str
    embedding_model: str
    embedding_dim: int
    created_at: datetime
    updated_at: datetime


class WorkspaceDetailOut(WorkspaceOut):
    document_count: int
    ready_document_count: int
    chunk_count: int


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    status: str
    error_message: str | None
    page_count: int | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    document: DocumentOut


class DocumentListResponse(BaseModel):
    items: list[DocumentOut]
    total: int


class ChatSessionCreate(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=200)


class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID | None
    title: str
    created_at: datetime
    updated_at: datetime


class CitationOut(BaseModel):
    rank: int
    chunk_id: int
    document_id: str
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    score: float
    rrf_score: float
    excerpt: str


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: uuid.UUID
    workspace_id: uuid.UUID
    role: str
    content: str
    rewritten_query: str | None
    citations: list[dict]
    metrics: dict
    created_at: datetime


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    stream: bool = True


class ChatTurnOut(BaseModel):
    user_message: ChatMessageOut
    assistant_message: ChatMessageOut


class MetricsSummaryOut(BaseModel):
    workspace_id: uuid.UUID
    query_count: int
    avg_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    avg_rerank_ms: float
    avg_llm_ttft_ms: float
    total_input_tokens: int
    total_output_tokens: int
