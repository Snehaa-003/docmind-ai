"""Phase 1 verification tests: config, DB schema, migrations, providers, and health."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pytest
from alembic.config import Config
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import create_engine, inspect, select

from alembic import command
from app.core.auth import CurrentUser, ensure_default_user, get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import ProviderError, ValidationError
from app.core.logging import StageTimings, TokenUsage
from app.db.base import Base
from app.db.models import (
    ChatMessage,
    ChatSession,
    Chunk,
    Document,
    DocumentStatus,
    MessageRole,
    Workspace,
    WorkspaceMember,
)
from app.db.session import dispose_db, get_session_factory, init_db
from app.main import create_app
from app.providers.base import BaseEmbeddingProvider, BaseLLMProvider, LLMMessage
from app.providers.factory import create_embedding_provider, create_llm_provider
from app.providers.gemini import GeminiLLMProvider, extract_text_content, is_transient_gemini_error


def test_settings_and_sync_url(tmp_path: Path) -> None:
    cfg = Settings(
        database_url="postgresql+asyncpg://u:p@localhost:5432/db",
        data_dir=tmp_path / "data",
    )
    assert cfg.sync_database_url == "postgresql+psycopg://u:p@localhost:5432/db"
    cfg.ensure_directories()
    assert cfg.uploads_dir.is_dir()
    assert cfg.indexes_dir.is_dir()
    assert cfg.reranker_cache_dir.is_dir()


def test_stage_timings_and_token_usage() -> None:
    timings = StageTimings()
    with timings.track("faiss"):
        pass
    timings.record("bm25", 4.567)
    data = timings.to_dict()
    assert "faiss" in data
    assert data["bm25"] == 4.57
    assert data["total"] >= 0

    usage = TokenUsage(input_tokens=120, output_tokens=30)
    assert usage.total_tokens == 150


def test_alembic_upgrade_creates_all_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()
    try:
        alembic_cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
        command.upgrade(alembic_cfg, "head")

        sync_engine = create_engine(f"sqlite:///{db_file.as_posix()}")
        tables = set(inspect(sync_engine).get_table_names())
        sync_engine.dispose()

        expected = {
            "users",
            "workspaces",
            "workspace_members",
            "documents",
            "chunks",
            "chat_sessions",
            "chat_messages",
            "eval_runs",
            "alembic_version",
        }
        assert expected.issubset(tables)
    finally:
        get_settings.cache_clear()


async def test_orm_models_and_chunk_bigint_id(test_settings: Settings) -> None:
    engine = init_db(test_settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = get_session_factory()
    try:
        async with factory() as session:
            user = await ensure_default_user(session, test_settings)
            ws = Workspace(
                owner_id=user.id,
                name="DSA Notes",
                slug="dsa-notes",
                embedding_model=test_settings.embedding_model,
                embedding_dim=test_settings.embedding_dim,
            )
            session.add(ws)
            await session.flush()

            session.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id))
            doc = Document(
                workspace_id=ws.id,
                filename="explanations.txt",
                mime_type="text/plain",
                file_size_bytes=1024,
                sha256_hash="a" * 64,
                storage_path="uploads/explanations.txt",
                status=DocumentStatus.READY.value,
                chunk_count=1,
            )
            session.add(doc)
            await session.flush()

            chunk = Chunk(
                workspace_id=ws.id,
                document_id=doc.id,
                chunk_index=0,
                content="Merge sort divides and merges.",
                token_count=7,
                metadata_json={"source": "explanations.txt"},
            )
            session.add(chunk)

            chat_session = ChatSession(workspace_id=ws.id, user_id=user.id, title="Merge Sort")
            session.add(chat_session)
            await session.flush()

            session.add(
                ChatMessage(
                    session_id=chat_session.id,
                    workspace_id=ws.id,
                    role=MessageRole.USER.value,
                    content="Explain merge sort",
                )
            )
            await session.commit()

            loaded_chunk = (await session.execute(select(Chunk))).scalar_one()
            assert isinstance(loaded_chunk.id, int)
            assert loaded_chunk.id >= 1
            assert loaded_chunk.metadata_json["source"] == "explanations.txt"
    finally:
        await dispose_db()


def test_provider_factory_and_content_normalization(test_settings: Settings) -> None:
    llm = create_llm_provider(test_settings)
    emb = create_embedding_provider(test_settings)
    assert isinstance(llm, BaseLLMProvider)
    assert isinstance(emb, BaseEmbeddingProvider)
    assert llm.provider_name == "gemini"
    assert emb.dimension == 3072

    multipart = [
        {"type": "text", "text": "Hello "},
        {"type": "thought", "thought": "internal"},
        "world",
    ]
    assert extract_text_content(multipart) == "Hello world"

    bad_provider_cfg = Settings(
        llm_provider="unknown",
        google_api_key=SecretStr("test"),
    )
    with pytest.raises(ValidationError):
        create_llm_provider(bad_provider_cfg)

    missing_key_cfg = Settings(google_api_key=None)
    with pytest.raises(ProviderError):
        create_llm_provider(missing_key_cfg)


async def test_gemini_transient_retry_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_transient_gemini_error(RuntimeError("503 UNAVAILABLE high demand"))
    assert not is_transient_gemini_error(ValueError("400 INVALID_ARGUMENT"))

    attempts: list[str] = []

    class _DummyResp:
        content = "Fallback succeeded"
        usage_metadata = {"input_tokens": 10, "output_tokens": 2}

    class _FakeClient:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def ainvoke(self, _msgs):
            attempts.append(self.model_name)
            if self.model_name == "primary-model":
                raise RuntimeError("503 UNAVAILABLE")
            return _DummyResp()

        async def astream(self, _msgs):
            attempts.append(self.model_name)
            if self.model_name == "primary-model":
                raise RuntimeError("503 UNAVAILABLE")
            yield _DummyResp()

    provider = GeminiLLMProvider(
        api_key="test-key",
        default_model="primary-model",
        fallback_models=["fallback-model"],
        retry_delays=(0.0,),
    )
    monkeypatch.setattr(provider, "_build_client", lambda m, _c: _FakeClient(m))

    resp = await provider.generate([LLMMessage(role="user", content="hi")])
    assert resp.content == "Fallback succeeded"
    assert resp.model == "fallback-model"
    assert attempts == ["primary-model", "primary-model", "fallback-model"]

    attempts.clear()
    chunks = [
        c async for c in provider.stream([LLMMessage(role="user", content="hi")])
    ]
    assert chunks[0].delta == "Fallback succeeded"
    assert chunks[-1].is_final is True


async def test_health_and_ready_endpoints(async_client: AsyncClient) -> None:
    health_resp = await async_client.get("/health", headers={"X-Request-ID": "req-123"})
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}
    assert health_resp.headers["X-Request-ID"] == "req-123"

    ready_resp = await async_client.get("/ready")
    assert ready_resp.status_code == 200
    body = ready_resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"database": "ok", "storage": "ok"}
    assert body["providers"]["llm"] == "gemini"


async def test_auth_enabled_rejects_missing_bearer(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="test",
        auth_enabled=True,
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'auth.db').as_posix()}",
        data_dir=tmp_path / "data",
    )
    cfg.ensure_directories()
    app = create_app(cfg)

    @app.get("/_test_auth")
    async def protected(user: Annotated[CurrentUser, Depends(get_current_user)]):
        return {"user_id": str(user.id)}

    engine = init_db(cfg)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/_test_auth")
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "unauthorized"
    finally:
        await dispose_db()
