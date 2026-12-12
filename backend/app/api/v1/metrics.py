"""Workspace metrics and performance telemetry endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.schemas import MetricsSummaryOut
from app.core.auth import CurrentUser, get_current_user
from app.db.session import get_db_session
from app.services import metrics_service

router = APIRouter(prefix="/api/v1/workspaces/{workspace_id}/metrics", tags=["metrics"])


@router.get("/summary", response_model=MetricsSummaryOut)
async def get_metrics_summary(
    workspace_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> MetricsSummaryOut:
    summary = await metrics_service.get_metrics_summary(
        db, workspace_id=workspace_id, user=user
    )
    return MetricsSummaryOut(**summary)
