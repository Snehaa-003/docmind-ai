"""Abstract interfaces for provider-independent LLMs and embeddings."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from app.core.logging import TokenUsage


@dataclass(frozen=True)
class LLMMessage:
    """Provider-agnostic chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMConfig:
    """Per-call generation configuration overrides."""

    model: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048


@dataclass(frozen=True)
class LLMResponse:
    """Normalized non-streaming LLM completion."""

    content: str
    model: str
    provider: str
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True)
class LLMStreamChunk:
    """Normalized streaming delta or final usage marker."""

    delta: str
    is_final: bool = False
    usage: TokenUsage | None = None


@runtime_checkable
class BaseLLMProvider(Protocol):
    """Contract that all LLM provider adapters must satisfy."""

    provider_name: str
    default_model: str

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> LLMResponse:
        """Generate a complete response asynchronously."""
        ...

    def stream(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream incremental text chunks asynchronously."""
        ...


@runtime_checkable
class BaseEmbeddingProvider(Protocol):
    """Contract that all embedding provider adapters must satisfy."""

    provider_name: str
    model_name: str
    dimension: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for document chunks."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Generate a vector embedding for a search query."""
        ...
