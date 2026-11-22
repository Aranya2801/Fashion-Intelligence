from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(ROOT / ".env"), env_prefix="", extra="ignore")

    app_name: str = "ARANYA Fashion Intelligence"
    environment: str = Field("development", alias="ARANYA_ENV")
    database_url: str = Field("postgresql+psycopg2://aranya:aranya@localhost:5432/aranya", alias="DATABASE_URL")
    jwt_secret: str = Field("change-me-in-production-please-32+chars", alias="JWT_SECRET")
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = Field(60 * 24, alias="ACCESS_TOKEN_MINUTES")
    cors_origins: list[str] = Field(["http://localhost:3000"], alias="CORS_ORIGINS")
    storage_dir: Path = Field(ROOT / "data" / "private", alias="ARANYA_STORAGE_DIR")
    max_upload_mb: int = Field(12, alias="MAX_UPLOAD_MB")
    anthropic_api_key: str | None = Field(None, alias="ANTHROPIC_API_KEY")
    reasoning_model: str = Field("claude-opus-5-5", alias="ARANYA_REASONING_MODEL")
    vision_model: str = Field("claude-sonnet-5-5", alias="ARANYA_VISION_MODEL")
    retain_body_photos_default: bool = Field(False, alias="RETAIN_BODY_PHOTOS")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache
def get_settings() -> Settings:
    return Settings()
