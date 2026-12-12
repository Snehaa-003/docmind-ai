"""Chat session and grounded SSE/REST Q&A endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.schemas import (
    ChatMessageOut,
    ChatRequest,
    ChatSessionCreate,
    ChatSessionOut,
    ChatTurnOut,
)
from app.core.auth import CurrentUser, get_current_user
from app.core.container import AppContainer, get_container
from app.db.session import get_db_session
from app.services import chat_service

router = APIRouter(prefix="/api/v1/workspaces/{workspace_id}/sessions", tags=["chat"])


@router.post("", response_model=ChatSessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(
    workspace_id: uuid.UUID,
    payload: ChatSessionCreate,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> ChatSessionOut:
    session = await chat_service.create_session(
        db, workspace_id=workspace_id, user=user, title=payload.title
    )
    return ChatSessionOut.model_validate(session)


@router.get("", response_model=list[ChatSessionOut])
async def list_sessions(
    workspace_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> list[ChatSessionOut]:
    sessions = await chat_service.list_sessions(db, workspace_id=workspace_id, user=user)
    return [ChatSessionOut.model_validate(s) for s in sessions]


@router.get("/{session_id}/messages", response_model=list[ChatMessageOut])
async def list_messages(
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> list[ChatMessageOut]:
    messages = await chat_service.list_messages(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    return [ChatMessageOut.model_validate(m) for m in messages]


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> None:
    await chat_service.delete_session(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )


@router.post("/{session_id}/chat", response_model=None)
async def chat(
    workspace_id: uuid.UUID,
    session_id: uuid.UUID,
    payload: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    rag = container.get_rag_pipeline()

    if not payload.stream:
        user_msg, assistant_msg = await chat_service.execute_chat_turn(
            db,
            workspace_id=workspace_id,
            session_id=session_id,
            user=user,
            query=payload.query,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            rag=rag,
        )
        return ChatTurnOut(
            user_message=ChatMessageOut.model_validate(user_msg),
            assistant_message=ChatMessageOut.model_validate(assistant_msg),
        )

    # Verify session ownership eagerly before opening SSE stream
    await chat_service.get_session_for_workspace(
        db, workspace_id=workspace_id, session_id=session_id, user=user
    )
    event_stream = chat_service.stream_chat_turn(
        db,
        workspace_id=workspace_id,
        session_id=session_id,
        user=user,
        query=payload.query,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        rag=rag,
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
