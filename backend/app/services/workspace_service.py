"""Workspace CRUD and membership isolation service."""

from __future__ import annotations

import asyncio
import re
import shutil
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser
from app.core.config import Settings
from app.core.exceptions import AuthorizationError, ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    Workspace,
    WorkspaceMember,
    WorkspaceRole,
)
from app.retrieval.bm25_store import WorkspaceBM25Store
from app.retrieval.faiss_store import WorkspaceFAISSStore

logger = get_logger(__name__)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9-]+")


def slugify(value: str) -> str:
    lowered = value.strip().lower().replace("_", "-").replace(" ", "-")
    cleaned = _SLUG_CLEAN_RE.sub("-", lowered).strip("-")
    if not cleaned:
        raise ValidationError("Workspace name or slug must contain alphanumeric characters.")
    return cleaned[:140]


async def create_workspace(
    db: AsyncSession,
    *,
    user: CurrentUser,
    settings: Settings,
    name: str,
    slug: str | None = None,
) -> Workspace:
    resolved_slug = slugify(slug or name)
    existing = (
        await db.execute(select(Workspace).where(Workspace.slug == resolved_slug))
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(f"Workspace with slug '{resolved_slug}' already exists.")

    ws = Workspace(
        owner_id=user.id,
        name=name.strip(),
        slug=resolved_slug,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
    )
    db.add(ws)
    await db.flush()

    db.add(
        WorkspaceMember(
            workspace_id=ws.id,
            user_id=user.id,
            role=WorkspaceRole.OWNER.value,
        )
    )
    await db.commit()
    await db.refresh(ws)
    logger.info("workspace_created", workspace_id=str(ws.id), slug=ws.slug, owner_id=str(user.id))
    return ws


async def list_workspaces(db: AsyncSession, *, user: CurrentUser) -> list[Workspace]:
    stmt = (
        select(Workspace)
        .join(WorkspaceMember, Workspace.id == WorkspaceMember.workspace_id)
        .where(WorkspaceMember.user_id == user.id)
        .order_by(Workspace.created_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def get_workspace_for_user(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
    require_owner: bool = False,
) -> Workspace:
    ws = (
        await db.execute(select(Workspace).where(Workspace.id == workspace_id))
    ).scalar_one_or_none()
    if ws is None:
        raise NotFoundError(f"Workspace {workspace_id} not found.")

    member = (
        await db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user.id,
            )
        )
    ).scalar_one_or_none()
    if member is None:
        raise AuthorizationError("You do not have access to this workspace.")
    if require_owner and member.role != WorkspaceRole.OWNER.value:
        raise AuthorizationError("Workspace owner privileges are required.")
    return ws


async def get_workspace_stats(db: AsyncSession, *, workspace_id: uuid.UUID) -> tuple[int, int, int]:
    total_docs = (
        await db.execute(
            select(func.count(Document.id)).where(Document.workspace_id == workspace_id)
        )
    ).scalar_one()
    ready_docs = (
        await db.execute(
            select(func.count(Document.id)).where(
                Document.workspace_id == workspace_id,
                Document.status == DocumentStatus.READY.value,
            )
        )
    ).scalar_one()
    total_chunks = (
        await db.execute(
            select(func.count(Chunk.id)).where(Chunk.workspace_id == workspace_id)
        )
    ).scalar_one()
    return int(total_docs), int(ready_docs), int(total_chunks)


async def delete_workspace(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
    settings: Settings,
    faiss_store: WorkspaceFAISSStore,
    bm25_store: WorkspaceBM25Store,
) -> None:
    ws = await get_workspace_for_user(
        db, workspace_id=workspace_id, user=user, require_owner=True
    )
    await faiss_store.delete_workspace_index(workspace_id)
    await bm25_store.invalidate(workspace_id)

    ws_uploads = settings.uploads_dir / str(workspace_id)
    if ws_uploads.exists():
        await asyncio.to_thread(shutil.rmtree, ws_uploads)

    await db.delete(ws)
    await db.commit()
    logger.info("workspace_deleted", workspace_id=str(workspace_id), user_id=str(user.id))
