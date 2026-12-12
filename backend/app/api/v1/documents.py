"""Document upload, status, listing, and deletion endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.schemas import DocumentListResponse, DocumentOut, DocumentUploadResponse
from app.core.auth import CurrentUser, get_current_user
from app.core.container import AppContainer, get_container
from app.db.session import get_db_session
from app.services import document_service, workspace_service

router = APIRouter(prefix="/api/v1/workspaces/{workspace_id}/documents", tags=["documents"])


@router.post("", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    workspace_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    container: Annotated[AppContainer, Depends(get_container)],
    file: Annotated[UploadFile, File()],
) -> DocumentUploadResponse:
    await workspace_service.get_workspace_for_user(
        db, workspace_id=workspace_id, user=user
    )
    raw_bytes = await file.read()
    pipeline = container.get_ingestion_pipeline()
    doc = await pipeline.stage_upload(
        db,
        workspace_id=workspace_id,
        filename=file.filename or "",
        content_type=file.content_type,
        raw_bytes=raw_bytes,
    )
    background_tasks.add_task(document_service.process_document_background, doc.id, container)
    return DocumentUploadResponse(document=DocumentOut.model_validate(doc))


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    workspace_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    items, total = await document_service.list_documents(
        db,
        workspace_id=workspace_id,
        user=user,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentOut.model_validate(d) for d in items],
        total=total,
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> DocumentOut:
    doc = await document_service.get_document(
        db, workspace_id=workspace_id, document_id=document_id, user=user
    )
    return DocumentOut.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> None:
    await workspace_service.get_workspace_for_user(
        db, workspace_id=workspace_id, user=user
    )
    pipeline = container.get_ingestion_pipeline()
    await pipeline.delete_document(
        db, workspace_id=workspace_id, document_id=document_id
    )
