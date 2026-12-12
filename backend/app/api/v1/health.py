"""Liveness and readiness endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.core.config import Settings, get_app_settings
from app.db.session import check_db_connection

router = APIRouter(tags=["system"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Lightweight liveness check."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(
    response: Response,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict:
    """Readiness probe verifying database connectivity and storage directories."""
    db_ok = await check_db_connection()
    storage_ok = settings.indexes_dir.exists() and settings.uploads_dir.exists()
    is_ready = db_ok and storage_ok

    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if is_ready else "degraded",
        "checks": {
            "database": "ok" if db_ok else "unavailable",
            "storage": "ok" if storage_ok else "unavailable",
        },
        "providers": {
            "llm": settings.llm_provider,
            "embedding": settings.embedding_provider,
            "reranker": settings.reranker_provider,
        },
    }
