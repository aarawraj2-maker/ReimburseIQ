"""Tests for /api/v1/health endpoints and response envelope structure."""

from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import AsyncClient
import pytest

from app.db.session import DatabaseHealthStatus, db_manager
from app.services.redis_service import RedisHealthStatus, RedisService, get_redis_service


@pytest.mark.asyncio
async def test_application_health_endpoint(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers

    body = response.json()
    assert body["success"] is True
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "timestamp" in body
    assert body["data"]["status"] == "healthy"
    assert body["data"]["app_name"] == "ReimburseIQ"
    assert body["data"]["api_version"] == "1.0.0"
    assert body["data"]["environment"] == "test"


@pytest.mark.asyncio
async def test_database_health_endpoint_with_live_sqlite_probe(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health/database")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["service"] == "database"
    assert body["data"]["status"] == "healthy"
    assert isinstance(body["data"]["latency_ms"], float)


@pytest.mark.asyncio
async def test_database_health_endpoint_reports_unhealthy_when_unreachable(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_probe = AsyncMock(
        return_value=DatabaseHealthStatus(
            healthy=False,
            latency_ms=12.5,
            detail="Database connection failed: ConnectionRefusedError",
        )
    )
    monkeypatch.setattr(db_manager, "check_health", mock_probe)

    response = await client.get("/api/v1/health/database")

    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert body["data"]["service"] == "database"
    assert body["data"]["status"] == "unhealthy"
    assert "ConnectionRefusedError" in body["data"]["detail"]


@pytest.mark.asyncio
async def test_redis_health_endpoint_reports_healthy_when_reachable(
    test_app: FastAPI, client: AsyncClient
) -> None:
    mock_redis = AsyncMock(spec=RedisService)
    mock_redis.check_health.return_value = RedisHealthStatus(
        healthy=True,
        latency_ms=1.4,
        detail="Redis connection verified via PING.",
    )
    test_app.dependency_overrides[get_redis_service] = lambda: mock_redis

    response = await client.get("/api/v1/health/redis")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["service"] == "redis"
    assert body["data"]["status"] == "healthy"
    assert body["data"]["latency_ms"] == 1.4


@pytest.mark.asyncio
async def test_redis_health_endpoint_reports_unhealthy_when_unreachable(
    test_app: FastAPI, client: AsyncClient
) -> None:
    mock_redis = AsyncMock(spec=RedisService)
    mock_redis.check_health.return_value = RedisHealthStatus(
        healthy=False,
        latency_ms=5.2,
        detail="Redis connection failed: ConnectionError: Error connecting to localhost:6379",
    )
    test_app.dependency_overrides[get_redis_service] = lambda: mock_redis

    response = await client.get("/api/v1/health/redis")

    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert body["data"]["service"] == "redis"
    assert body["data"]["status"] == "unhealthy"
    assert "ConnectionError" in body["data"]["detail"]
