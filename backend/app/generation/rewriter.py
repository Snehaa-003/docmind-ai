"""Multi-turn query condensation using the configured BaseLLMProvider."""

from __future__ import annotations

from app.core.logging import get_logger
from app.generation.prompts import build_rewrite_messages
from app.providers.base import BaseLLMProvider, LLMConfig, LLMMessage

logger = get_logger(__name__)


async def condense_query(
    llm: BaseLLMProvider,
    *,
    query: str,
    history: list[LLMMessage],
) -> str:
    """
    Condense a follow-up question into a standalone search query.

    Returns the original query unchanged when there is no conversation history
    or if rewriting yields an empty string.
    """
    if not history:
        return query

    messages = build_rewrite_messages(query=query, history=history)
    response = await llm.generate(
        messages,
        config=LLMConfig(temperature=0.0, max_tokens=160),
    )
    rewritten = response.content.strip()
    if not rewritten:
        return query
    logger.debug("query_rewritten", original=query, rewritten=rewritten)
    return rewritten
