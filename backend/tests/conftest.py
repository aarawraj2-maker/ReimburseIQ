"""Shared test configuration and fixtures."""

import os

# Provide deterministic test defaults before importing application modules.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("APP_NAME", "ReimburseIQ")
os.environ.setdefault("SECRET_KEY", "test-secret-key-minimum-32-chars-long")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
os.environ.setdefault("CORS_ORIGINS", "http://localhost:3000")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from collections.abc import AsyncIterator
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings, get_settings
from app.db.session import db_manager
from app.main import create_app
from app.services.redis_service import redis_service


@pytest.fixture
def test_settings() -> Settings:
    """Build isolated Settings instance for tests."""
    return Settings(
        APP_ENV="test",
        APP_NAME="ReimburseIQ",
        SECRET_KEY="test-secret-key-minimum-32-chars-long",
        DATABASE_URL="sqlite+aiosqlite:///:memory:",
        REDIS_URL="redis://localhost:6379/15",
        CORS_ORIGINS=["http://localhost:3000"],
        LOG_LEVEL="WARNING",
    )


@pytest_asyncio.fixture
async def test_app(test_settings: Settings) -> AsyncIterator[FastAPI]:
    """Create FastAPI app with managed lifespan and clean resource teardown."""
    get_settings.cache_clear()
    await redis_service.close()
    await db_manager.close()

    app = create_app(settings_override=test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    async with app.router.lifespan_context(app):
        yield app

    app.dependency_overrides.clear()
    await redis_service.close()
    await db_manager.close()


@pytest_asyncio.fixture
async def client(test_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Async HTTP client bound to the test FastAPI application."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
