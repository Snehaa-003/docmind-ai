"""Chat session persistence and streaming/non-streaming RAG turn execution."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.db.models import ChatMessage, ChatSession, MessageRole, utcnow
from app.generation.rag_pipeline import RAGPipeline
from app.providers.base import LLMMessage
from app.services.workspace_service import get_workspace_for_user

logger = get_logger(__name__)


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _auto_title_from_query(query: str) -> str:
    cleaned = " ".join(query.strip().split())
    if len(cleaned) <= 60:
        return cleaned or "New Chat"
    return cleaned[:57].rstrip() + "..."


async def create_session(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
    title: str = "New Chat",
) -> ChatSession:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)
    session = ChatSession(
        workspace_id=workspace_id,
        user_id=user.id,
        title=title.strip() or "New Chat",
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def list_sessions(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
) -> list[ChatSession]:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)
    stmt = (
        select(ChatSession)
        .where(ChatSession.workspace_id == workspace_id)
        .order_by(ChatSession.updated_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def get_session_for_workspace(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    user: CurrentUser,
) -> ChatSession:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)
    chat_session = (
        await db.execute(
            select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.workspace_id == workspace_id,
            )
        )
    ).scalar_one_or_none()
    if chat_session is None:
        raise NotFoundError(f"Chat session {session_id} not found.")
    return chat_session


async def list_messages(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    user: CurrentUser,
) -> list[ChatMessage]:
    await get_session_for_workspace(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    stmt = (
        select(ChatMessage)
        .where(
            ChatMessage.session_id == session_id,
            ChatMessage.workspace_id == workspace_id,
        )
        .order_by(ChatMessage.created_at.asc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def delete_session(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    user: CurrentUser,
) -> None:
    chat_session = await get_session_for_workspace(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    await db.delete(chat_session)
    await db.commit()


async def _load_recent_history(
    db: AsyncSession, session_id: uuid.UUID, limit: int = 8
) -> list[LLMMessage]:
    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
    )
    rows = list((await db.execute(stmt)).scalars().all())
    rows.reverse()
    return [
        LLMMessage(
            role="assistant" if r.role == MessageRole.ASSISTANT.value else "user",
            content=r.content,
        )
        for r in rows
    ]


async def execute_chat_turn(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    user: CurrentUser,
    query: str,
    document_ids: list[uuid.UUID] | None,
    top_k: int | None,
    rag: RAGPipeline,
) -> tuple[ChatMessage, ChatMessage]:
    """Run non-streaming RAG turn and persist both user and assistant messages."""
    chat_session = await get_session_for_workspace(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    history = await _load_recent_history(db, session_id)

    user_msg = ChatMessage(
        session_id=session_id,
        workspace_id=workspace_id,
        role=MessageRole.USER.value,
        content=query,
    )
    db.add(user_msg)
    if chat_session.title == "New Chat" and not history:
        chat_session.title = _auto_title_from_query(query)
    chat_session.updated_at = utcnow()
    await db.commit()
    await db.refresh(user_msg)

    result = await rag.run(
        db,
        workspace_id=workspace_id,
        query=query,
        history=history,
        document_ids=document_ids,
        top_k=top_k,
    )

    assistant_msg = ChatMessage(
        session_id=session_id,
        workspace_id=workspace_id,
        role=MessageRole.ASSISTANT.value,
        content=result.answer,
        rewritten_query=result.rewritten_query,
        citations=result.citations,
        metrics={
            "timings_ms": result.timings_ms,
            "tokens": result.usage.to_dict(),
        },
    )
    db.add(assistant_msg)
    chat_session.updated_at = utcnow()
    await db.commit()
    await db.refresh(assistant_msg)
    return user_msg, assistant_msg


async def stream_chat_turn(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    user: CurrentUser,
    query: str,
    document_ids: list[uuid.UUID] | None,
    top_k: int | None,
    rag: RAGPipeline,
) -> AsyncIterator[str]:
    """Stream SSE events and persist user + assistant turns in PostgreSQL."""
    chat_session = await get_session_for_workspace(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    history = await _load_recent_history(db, session_id)

    user_msg = ChatMessage(
        session_id=session_id,
        workspace_id=workspace_id,
        role=MessageRole.USER.value,
        content=query,
    )
    db.add(user_msg)
    if chat_session.title == "New Chat" and not history:
        chat_session.title = _auto_title_from_query(query)
    chat_session.updated_at = utcnow()
    await db.commit()
    await db.refresh(user_msg)

    try:
        async for ev in rag.stream(
            db,
            workspace_id=workspace_id,
            query=query,
            history=history,
            document_ids=document_ids,
            top_k=top_k,
        ):
            if ev.event == "metrics":
                assistant_msg = ChatMessage(
                    session_id=session_id,
                    workspace_id=workspace_id,
                    role=MessageRole.ASSISTANT.value,
                    content=ev.data["answer"],
                    rewritten_query=ev.data["rewritten_query"],
                    citations=ev.data["citations"],
                    metrics={
                        "timings_ms": ev.data["timings_ms"],
                        "tokens": ev.data["tokens"],
                    },
                )
                db.add(assistant_msg)
                chat_session.updated_at = utcnow()
                await db.commit()
                await db.refresh(assistant_msg)

                yield _format_sse(
                    "metrics",
                    {
                        "message_id": str(assistant_msg.id),
                        "timings_ms": ev.data["timings_ms"],
                        "tokens": ev.data["tokens"],
                    },
                )
            else:
                yield _format_sse(ev.event, ev.data)
    except Exception as exc:
        logger.exception("chat_stream_error", session_id=str(session_id), error=str(exc))
        yield _format_sse("error", {"message": str(exc)})
