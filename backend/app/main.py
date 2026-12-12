"""FastAPI application entrypoint, middleware, and exception handlers."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.chat import router as chat_router
from app.api.v1.documents import router as documents_router
from app.api.v1.health import router as health_router
from app.api.v1.metrics import router as metrics_router
from app.api.v1.workspaces import router as workspaces_router
from app.core.config import Settings, get_settings
from app.core.container import AppContainer
from app.core.exceptions import DocMindError
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_db, init_db
from app.retrieval.reranker.flashrank_reranker import FlashRankReranker

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    settings.ensure_directories()
    init_db(settings)

    container: AppContainer = app.state.container
    if settings.app_env != "test" and isinstance(container.reranker, FlashRankReranker):
        await container.reranker.warmup()

    logger.info(
        "app_started",
        app_name=settings.app_name,
        env=settings.app_env,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        reranker_provider=settings.reranker_provider,
    )
    try:
        yield
    finally:
        await dispose_db()
        logger.info("app_stopped")


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_logs=cfg.log_json)

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.container = container or AppContainer(cfg)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(DocMindError)
    async def docmind_error_handler(request: Request, exc: DocMindError) -> JSONResponse:
        request_id = structlog.contextvars.get_contextvars().get("request_id")
        logger.warning(
            "domain_error",
            error_code=exc.error_code,
            message=exc.message,
            status_code=exc.status_code,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "request_id": request_id,
                }
            },
        )

    app.include_router(health_router)
    app.include_router(workspaces_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(metrics_router)
    return app


app = create_app()
