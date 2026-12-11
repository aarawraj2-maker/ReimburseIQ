"""Tests for DatabaseManager, RedisService, and session lifecycle."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings
from app.db.session import DatabaseManager
from app.services.redis_service import RedisService


@pytest.mark.asyncio
async def test_database_manager_handles_uninitialized_and_live_probe(
    test_settings: Settings,
) -> None:
    manager = DatabaseManager()
    uninitialized = await manager.check_health()
    assert uninitialized.healthy is False

    manager.init(test_settings)
    healthy = await manager.check_health()
    assert healthy.healthy is True
    assert healthy.latency_ms is not None

    async for session in manager.get_session():
        assert session is not None

    await manager.close()


@pytest.mark.asyncio
async def test_redis_service_reports_unhealthy_on_connection_error(
    test_settings: Settings,
) -> None:
    service = RedisService()
    uninitialized = await service.check_health()
    assert uninitialized.healthy is False

    service.init(test_settings)
    mock_client = MagicMock()
    mock_client.ping = AsyncMock(side_effect=RedisConnectionError("Connection refused"))
    mock_client.aclose = AsyncMock()
    service._client = mock_client

    status = await service.check_health()
    assert status.healthy is False
    assert "ConnectionError" in status.detail

    await service.close()
    mock_client.aclose.assert_awaited_once()
