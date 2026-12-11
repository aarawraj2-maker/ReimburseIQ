"""Async SQLAlchemy 2.0 engine, connection pool, and transaction-safe session management."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
import logging
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DatabaseHealthStatus:
    """Result of an active database connectivity probe."""

    healthy: bool
    latency_ms: float | None
    detail: str


class DatabaseManager:
    """Manages async SQLAlchemy engine lifecycle and session creation."""

    def __init__(self) -> None:
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def engine(self) -> AsyncEngine | None:
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession] | None:
        return self._session_factory

    def init(self, settings: Settings) -> None:
        """Initialize the async engine and session factory."""
        if self._engine is not None:
            return

        engine_kwargs: dict[str, Any] = {
            "echo": settings.DB_ECHO,
            "pool_pre_ping": True,
        }

        if not settings.DATABASE_URL.startswith("sqlite+aiosqlite://"):
            engine_kwargs.update(
                {
                    "pool_size": settings.DB_POOL_SIZE,
                    "max_overflow": settings.DB_MAX_OVERFLOW,
                    "pool_timeout": settings.DB_POOL_TIMEOUT,
                    "pool_recycle": settings.DB_POOL_RECYCLE,
                }
            )

        self._engine = create_async_engine(settings.DATABASE_URL, **engine_kwargs)
        self._session_factory = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        logger.info("Database engine initialized (pool_pre_ping=True)")

    async def close(self) -> None:
        """Dispose database engine and release pooled connections."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            logger.info("Database engine disposed cleanly")

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Yield a transaction-safe AsyncSession with automatic commit/rollback."""
        if self._session_factory is None:
            raise RuntimeError("DatabaseManager is not initialized.")

        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def check_health(self) -> DatabaseHealthStatus:
        """Execute a live SELECT 1 probe against the configured database."""
        if self._engine is None:
            return DatabaseHealthStatus(
                healthy=False,
                latency_ms=None,
                detail="Database engine is not initialized.",
            )

        started_at = time.perf_counter()
        try:
            async with self._engine.connect() as connection:
                result = await connection.execute(text("SELECT 1"))
                scalar = result.scalar_one()
                if scalar != 1:
                    return DatabaseHealthStatus(
                        healthy=False,
                        latency_ms=None,
                        detail=f"Unexpected database health probe result: {scalar}",
                    )
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            return DatabaseHealthStatus(
                healthy=True,
                latency_ms=latency_ms,
                detail="PostgreSQL connection verified via SELECT 1.",
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.warning("Database health check failed: %s", exc)
            return DatabaseHealthStatus(
                healthy=False,
                latency_ms=latency_ms,
                detail=f"Database connection failed: {type(exc).__name__}: {exc}",
            )


db_manager = DatabaseManager()


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a transaction-safe database session."""
    async for session in db_manager.get_session():
        yield session
