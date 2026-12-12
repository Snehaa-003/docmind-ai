"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Request
from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for DocMind AI."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "DocMind AI"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool = False
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # Auth (disabled by default for local dev; ready for JWT enforcement)
    auth_enabled: bool = False
    default_user_email: str = "local@docmind.ai"
    default_user_name: str = "Local Developer"

    # Database
    database_url: str = (
        "postgresql+asyncpg://docmind:docmind_dev_password@localhost:5432/docmind"
    )

    # LLM & Embedding Providers
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
    )
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048

    embedding_provider: str = "gemini"
    embedding_model: str = "models/gemini-embedding-001"
    embedding_dim: int = 3072

    google_api_key: SecretStr | None = None

    # Storage & Ingestion
    data_dir: Path = Path("./data")
    max_upload_size_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Hybrid Retrieval & Reranking
    retrieval_faiss_top_k: int = 20
    retrieval_bm25_top_k: int = 20
    retrieval_rrf_k: int = 60
    reranker_provider: str = "flashrank"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_top_k: int = 5
    reranker_min_score: float = 0.15

    @computed_field
    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @computed_field
    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @computed_field
    @property
    def reranker_cache_dir(self) -> Path:
        return self.data_dir / "models" / "flashrank"

    @computed_field
    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.indexes_dir.mkdir(parents=True, exist_ok=True)
        self.reranker_cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def sync_database_url(self) -> str:
        """Return a synchronous SQLAlchemy URL for Alembic migrations."""
        if "+asyncpg" in self.database_url:
            return self.database_url.replace("+asyncpg", "+psycopg")
        if "+aiosqlite" in self.database_url:
            return self.database_url.replace("+aiosqlite", "")
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def get_app_settings(request: Request) -> Settings:
    """FastAPI dependency returning settings bound to the running app instance."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()
