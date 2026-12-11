"""Tests for environment configuration and validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_parses_comma_separated_cors_origins() -> None:
    settings = Settings(
        SECRET_KEY="test-secret-key-minimum-32-chars-long",
        DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db",
        REDIS_URL="redis://localhost:6379/0",
        CORS_ORIGINS="http://localhost:3000, https://app.example.com",
    )
    assert settings.CORS_ORIGINS == ["http://localhost:3000", "https://app.example.com"]


def test_settings_rejects_sync_database_url() -> None:
    with pytest.raises(ValidationError, match="async driver"):
        Settings(
            SECRET_KEY="test-secret-key-minimum-32-chars-long",
            DATABASE_URL="postgresql://user:pass@localhost:5432/db",
            REDIS_URL="redis://localhost:6379/0",
        )


def test_settings_rejects_invalid_redis_url() -> None:
    with pytest.raises(ValidationError, match="REDIS_URL"):
        Settings(
            SECRET_KEY="test-secret-key-minimum-32-chars-long",
            DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db",
            REDIS_URL="http://localhost:6379/0",
        )


def test_settings_rejects_weak_production_secret() -> None:
    with pytest.raises(ValidationError, match="Production SECRET_KEY"):
        Settings(
            APP_ENV="production",
            SECRET_KEY="change-me-in-local-env-minimum-32-characters-long",
            DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db",
            REDIS_URL="redis://localhost:6379/0",
            CORS_ORIGINS=["https://reimburseiq.example.com"],
        )


def test_settings_normalizes_api_prefix_and_log_level() -> None:
    settings = Settings(
        SECRET_KEY="test-secret-key-minimum-32-chars-long",
        DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db",
        REDIS_URL="redis://localhost:6379/0",
        API_V1_PREFIX="api/v1/",
        LOG_LEVEL="debug",
    )
    assert settings.API_V1_PREFIX == "/api/v1"
    assert settings.LOG_LEVEL == "DEBUG"
