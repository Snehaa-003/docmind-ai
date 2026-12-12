"""Shared pytest fixtures for DocMind AI tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.core.config import Settings
from app.db.base import Base
from app.db.session import dispose_db, get_engine, init_db
from app.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "test_docmind.db"
    return Settings(
        app_env="test",
        log_level="WARNING",
        log_json=False,
        auth_enabled=False,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        data_dir=tmp_path / "data",
        google_api_key=SecretStr("test-api-key"),
    )


@pytest.fixture
async def async_client(test_settings: Settings):
    test_settings.ensure_directories()
    app = create_app(test_settings)
    engine = init_db(test_settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            yield client
    finally:
        await dispose_db()
        # Reset default engine cleanly
        _ = get_engine
