"""Application configuration and environment validation."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Core
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    APP_NAME: str = "ReimburseIQ"
    API_VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    SECRET_KEY: str = Field(..., min_length=16)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Service URLs & CORS
    FRONTEND_URL: str = "http://localhost:3000"
    BACKEND_URL: str = "http://localhost:8000"
    CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # PostgreSQL Configuration
    POSTGRES_USER: str = "reimburseiq"
    POSTGRES_PASSWORD: str = "reimburseiq_dev_password"
    POSTGRES_DB: str = "reimburseiq_db"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    DATABASE_URL: str = Field(..., min_length=1)
    DB_POOL_SIZE: int = Field(default=10, ge=1, le=100)
    DB_MAX_OVERFLOW: int = Field(default=20, ge=0, le=100)
    DB_POOL_TIMEOUT: int = Field(default=30, ge=1, le=300)
    DB_POOL_RECYCLE: int = Field(default=1800, ge=60)
    DB_ECHO: bool = False

    # Redis Configuration
    REDIS_URL: str = Field(..., min_length=1)
    REDIS_CONNECT_TIMEOUT: float = Field(default=5.0, gt=0)
    REDIS_SOCKET_TIMEOUT: float = Field(default=5.0, gt=0)

    # Future AI Provider Placeholders (Inactive in Phase 1)
    AI_GOVERNANCE_ENABLED: bool = False
    AI_DEFAULT_PROVIDER: str | None = None
    AI_FALLBACK_PROVIDER: str | None = None
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    AI_EMBEDDING_MODEL: str | None = None
    AI_MONTHLY_BUDGET_USD: float = Field(default=100.0, ge=0)
    AI_SEMANTIC_CACHE_TTL_SECONDS: int = Field(default=3600, ge=0)

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Normalize log level to uppercase."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Parse comma-separated or list CORS origins."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                parsed = json.loads(stripped)
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        return [str(origin).strip() for origin in value if str(origin).strip()]

    @field_validator("API_V1_PREFIX")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API prefix starts with a slash and has no trailing slash."""
        normalized = value.strip()
        if not normalized.startswith("/"):
            normalized = f"/{normalized}"
        return normalized.rstrip("/") or "/api/v1"

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Ensure async database driver scheme is configured."""
        allowed_prefixes = ("postgresql+asyncpg://", "sqlite+aiosqlite://")
        if not value.startswith(allowed_prefixes):
            raise ValueError(
                "DATABASE_URL must use an async driver (postgresql+asyncpg:// or sqlite+aiosqlite://)."
            )
        return value

    @field_validator("REDIS_URL")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        """Ensure Redis URL uses a valid Redis scheme."""
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must start with redis:// or rediss://.")
        return value

    @model_validator(mode="after")
    def validate_environment_security(self) -> "Settings":
        """Enforce stricter security invariants in production."""
        if self.APP_ENV == "production":
            if len(self.SECRET_KEY) < 32 or "change-me" in self.SECRET_KEY.lower():
                raise ValueError(
                    "Production SECRET_KEY must be at least 32 characters and not a default placeholder."
                )
            if not self.CORS_ORIGINS:
                raise ValueError("CORS_ORIGINS must not be empty in production.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
