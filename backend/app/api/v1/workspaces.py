"""Workspace CRUD endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.schemas import WorkspaceCreate, WorkspaceDetailOut, WorkspaceOut
from app.core.auth import CurrentUser, get_current_user
from app.core.config import Settings, get_app_settings
from app.core.container import AppContainer, get_container
from app.db.session import get_db_session
from app.services import workspace_service

router = APIRouter(prefix="/api/v1/workspaces", tags=["workspaces"])


@router.post("", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
async def create_workspace(
    payload: WorkspaceCreate,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> WorkspaceOut:
    ws = await workspace_service.create_workspace(
        db,
        user=user,
        settings=settings,
        name=payload.name,
        slug=payload.slug,
    )
    return WorkspaceOut.model_validate(ws)


@router.get("", response_model=list[WorkspaceOut])
async def list_workspaces(
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> list[WorkspaceOut]:
    workspaces = await workspace_service.list_workspaces(db, user=user)
    return [WorkspaceOut.model_validate(ws) for ws in workspaces]


@router.get("/{workspace_id}", response_model=WorkspaceDetailOut)
async def get_workspace(
    workspace_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> WorkspaceDetailOut:
    ws = await workspace_service.get_workspace_for_user(
        db, workspace_id=workspace_id, user=user
    )
    doc_count, ready_count, chunk_count = await workspace_service.get_workspace_stats(
        db, workspace_id=workspace_id
    )
    base = WorkspaceOut.model_validate(ws)
    return WorkspaceDetailOut(
        **base.model_dump(),
        document_count=doc_count,
        ready_document_count=ready_count,
        chunk_count=chunk_count,
    )


@router.delete("/{workspace_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_workspace(
    workspace_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> None:
    await workspace_service.delete_workspace(
        db,
        workspace_id=workspace_id,
        user=user,
        settings=settings,
        faiss_store=container.faiss_store,
        bm25_store=container.bm25_store,
    )
