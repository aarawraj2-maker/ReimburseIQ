"""Centralized async Redis client abstraction and health check service."""

from dataclasses import dataclass
import logging
import time

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RedisHealthStatus:
    """Result of an active Redis PING connectivity probe."""

    healthy: bool
    latency_ms: float | None
    detail: str


class RedisService:
    """Manages async Redis connection lifecycle and cache operations."""

    def __init__(self) -> None:
        self._client: Redis | None = None

    @property
    def client(self) -> Redis | None:
        return self._client

    def init(self, settings: Settings) -> None:
        """Initialize the async Redis client from application settings."""
        if self._client is not None:
            return

        self._client = Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=settings.REDIS_CONNECT_TIMEOUT,
            socket_timeout=settings.REDIS_SOCKET_TIMEOUT,
            health_check_interval=30,
        )
        logger.info("Redis client initialized")

    async def close(self) -> None:
        """Close the async Redis client and connection pool."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            logger.info("Redis client closed cleanly")

    async def check_health(self) -> RedisHealthStatus:
        """Verify live Redis connectivity using PING."""
        if self._client is None:
            return RedisHealthStatus(
                healthy=False,
                latency_ms=None,
                detail="Redis client is not initialized.",
            )

        started_at = time.perf_counter()
        try:
            pong = await self._client.ping()
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            if pong is not True:
                return RedisHealthStatus(
                    healthy=False,
                    latency_ms=latency_ms,
                    detail=f"Unexpected Redis PING response: {pong!r}",
                )
            return RedisHealthStatus(
                healthy=True,
                latency_ms=latency_ms,
                detail="Redis connection verified via PING.",
            )
        except (RedisError, OSError, TimeoutError) as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.warning("Redis health check failed: %s", exc)
            return RedisHealthStatus(
                healthy=False,
                latency_ms=latency_ms,
                detail=f"Redis connection failed: {type(exc).__name__}: {exc}",
            )

    async def get(self, key: str) -> str | None:
        """Fetch a string value by key from Redis."""
        if self._client is None:
            raise RuntimeError("RedisService is not initialized.")
        return await self._client.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int | None = None) -> bool:
        """Store a string value in Redis with optional TTL."""
        if self._client is None:
            raise RuntimeError("RedisService is not initialized.")
        result = await self._client.set(name=key, value=value, ex=ttl_seconds)
        return bool(result)

    async def delete(self, key: str) -> int:
        """Delete a key from Redis."""
        if self._client is None:
            raise RuntimeError("RedisService is not initialized.")
        return int(await self._client.delete(key))


redis_service = RedisService()


def get_redis_service() -> RedisService:
    """FastAPI dependency returning the centralized Redis service."""
    return redis_service
