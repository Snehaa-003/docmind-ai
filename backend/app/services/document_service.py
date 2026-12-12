"""Document management service with background ingestion task runner."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser
from app.core.container import AppContainer
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.db.models import Document
from app.db.session import get_session_factory
from app.services.workspace_service import get_workspace_for_user

logger = get_logger(__name__)


async def process_document_background(
    document_id: uuid.UUID,
    container: AppContainer,
) -> None:
    """Background task running ingestion with an isolated database session."""
    factory = get_session_factory()
    pipeline = container.get_ingestion_pipeline()
    async with factory() as db:
        try:
            await pipeline.process_document(db, document_id)
        except Exception as exc:
            logger.error(
                "background_ingestion_error",
                document_id=str(document_id),
                error=str(exc),
            )


async def list_documents(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
    status_filter: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Document], int]:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)

    filters = [Document.workspace_id == workspace_id]
    if status_filter:
        filters.append(Document.status == status_filter)

    total = (
        await db.execute(select(func.count(Document.id)).where(*filters))
    ).scalar_one()

    stmt = (
        select(Document)
        .where(*filters)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    items = list((await db.execute(stmt)).scalars().all())
    return items, int(total)


async def get_document(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    user: CurrentUser,
) -> Document:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)
    doc = (
        await db.execute(
            select(Document).where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
            )
        )
    ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return doc
