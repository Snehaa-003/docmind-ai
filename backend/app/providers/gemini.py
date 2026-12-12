"""Google Gemini implementations of BaseLLMProvider and BaseEmbeddingProvider."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core.exceptions import ProviderError
from app.core.logging import TokenUsage, get_logger
from app.providers.base import (
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamChunk,
)

logger = get_logger(__name__)

_TRANSIENT_MARKERS = (
    "503",
    "429",
    "unavailable",
    "resource_exhausted",
    "high demand",
    "overloaded",
    "temporarily",
    "rate limit",
)


def is_transient_gemini_error(exc: Exception) -> bool:
    """Return True if an exception looks like a temporary capacity/rate error."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def extract_text_content(content: Any) -> str:
    """Normalize Gemini string or multipart list content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content or "")


def extract_token_usage(message: Any) -> TokenUsage:
    """Extract input/output token counts from LangChain AIMessage metadata."""
    usage_meta = getattr(message, "usage_metadata", None) or {}
    return TokenUsage(
        input_tokens=int(usage_meta.get("input_tokens", 0) or 0),
        output_tokens=int(usage_meta.get("output_tokens", 0) or 0),
    )


def _to_langchain_messages(messages: list[LLMMessage]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for msg in messages:
        if msg.role == "system":
            converted.append(SystemMessage(content=msg.content))
        elif msg.role == "assistant":
            converted.append(AIMessage(content=msg.content))
        else:
            converted.append(HumanMessage(content=msg.content))
    return converted


class GeminiLLMProvider:
    """Google Gemini chat adapter with transient retry and fallback models."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gemini-3.5-flash-lite",
        fallback_models: list[str] | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 2048,
        retry_delays: tuple[float, ...] = (0.8, 2.0),
    ) -> None:
        if not api_key or api_key == "your_google_api_key_here":
            raise ProviderError("GOOGLE_API_KEY is not configured.")
        self._api_key = api_key
        self.default_model = default_model
        self._fallback_models = list(fallback_models or [])
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._retry_delays = retry_delays

    def _candidate_models(self, config: LLMConfig | None) -> list[str]:
        primary = (config.model if config and config.model else self.default_model).strip()
        seen: list[str] = [primary]
        for fb in self._fallback_models:
            cleaned = fb.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen

    def _build_client(
        self, model_name: str, config: LLMConfig | None
    ) -> ChatGoogleGenerativeAI:
        temperature = config.temperature if config else self._default_temperature
        max_tokens = config.max_tokens if config else self._default_max_tokens
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=self._api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> LLMResponse:
        lc_messages = _to_langchain_messages(messages)
        models = self._candidate_models(config)
        last_exc: Exception | None = None

        for model_idx, model_name in enumerate(models):
            client = self._build_client(model_name, config)
            attempts = 1 + len(self._retry_delays)
            for attempt in range(attempts):
                try:
                    response = await client.ainvoke(lc_messages)
                    return LLMResponse(
                        content=extract_text_content(response.content).strip(),
                        model=model_name,
                        provider=self.provider_name,
                        usage=extract_token_usage(response),
                    )
                except Exception as exc:
                    last_exc = exc
                    if not is_transient_gemini_error(exc):
                        raise ProviderError(f"Gemini generation failed: {exc}") from exc
                    if attempt < len(self._retry_delays):
                        delay = self._retry_delays[attempt]
                        logger.warning(
                            "gemini_transient_retry",
                            model=model_name,
                            attempt=attempt + 1,
                            delay_s=delay,
                            error=str(exc),
                        )
                        await asyncio.sleep(delay)
            if model_idx + 1 < len(models):
                logger.warning(
                    "gemini_fallback_model",
                    failed_model=model_name,
                    next_model=models[model_idx + 1],
                )

        raise ProviderError(f"Gemini generation failed: {last_exc}") from last_exc

    async def stream(
        self,
        messages: list[LLMMessage],
        config: LLMConfig | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        lc_messages = _to_langchain_messages(messages)
        models = self._candidate_models(config)
        last_exc: Exception | None = None

        for model_idx, model_name in enumerate(models):
            client = self._build_client(model_name, config)
            attempts = 1 + len(self._retry_delays)
            for attempt in range(attempts):
                yielded_any = False
                final_usage = TokenUsage()
                try:
                    async for chunk in client.astream(lc_messages):
                        delta = extract_text_content(chunk.content)
                        chunk_usage = extract_token_usage(chunk)
                        if chunk_usage.total_tokens > 0:
                            final_usage = chunk_usage
                        if delta:
                            yielded_any = True
                            yield LLMStreamChunk(delta=delta, is_final=False)
                    yield LLMStreamChunk(delta="", is_final=True, usage=final_usage)
                    return
                except Exception as exc:
                    last_exc = exc
                    if yielded_any or not is_transient_gemini_error(exc):
                        raise ProviderError(f"Gemini streaming failed: {exc}") from exc
                    if attempt < len(self._retry_delays):
                        delay = self._retry_delays[attempt]
                        logger.warning(
                            "gemini_stream_transient_retry",
                            model=model_name,
                            attempt=attempt + 1,
                            delay_s=delay,
                            error=str(exc),
                        )
                        await asyncio.sleep(delay)
            if model_idx + 1 < len(models):
                logger.warning(
                    "gemini_stream_fallback_model",
                    failed_model=model_name,
                    next_model=models[model_idx + 1],
                )

        raise ProviderError(f"Gemini streaming failed: {last_exc}") from last_exc


class GeminiEmbeddingProvider:
    """Google Gemini embedding adapter implementing BaseEmbeddingProvider."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "models/gemini-embedding-001",
        dimension: int = 3072,
        retry_delays: tuple[float, ...] = (0.8, 2.0),
    ) -> None:
        if not api_key or api_key == "your_google_api_key_here":
            raise ProviderError("GOOGLE_API_KEY is not configured.")
        self.model_name = model_name
        self.dimension = dimension
        self._retry_delays = retry_delays
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=api_key,
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_exc: Exception | None = None
        for attempt in range(1 + len(self._retry_delays)):
            try:
                return await asyncio.to_thread(self._embeddings.embed_documents, texts)
            except Exception as exc:
                last_exc = exc
                if not is_transient_gemini_error(exc) or attempt >= len(self._retry_delays):
                    raise ProviderError(f"Gemini document embedding failed: {exc}") from exc
                await asyncio.sleep(self._retry_delays[attempt])
        raise ProviderError(f"Gemini document embedding failed: {last_exc}") from last_exc

    async def embed_query(self, text: str) -> list[float]:
        last_exc: Exception | None = None
        for attempt in range(1 + len(self._retry_delays)):
            try:
                return await asyncio.to_thread(self._embeddings.embed_query, text)
            except Exception as exc:
                last_exc = exc
                if not is_transient_gemini_error(exc) or attempt >= len(self._retry_delays):
                    raise ProviderError(f"Gemini query embedding failed: {exc}") from exc
                await asyncio.sleep(self._retry_delays[attempt])
        raise ProviderError(f"Gemini query embedding failed: {last_exc}") from last_exc
