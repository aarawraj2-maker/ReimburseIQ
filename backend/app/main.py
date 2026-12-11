"""FastAPI application entrypoint and lifecycle management."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.db.session import db_manager
from app.middleware.request_id import RequestIDMiddleware
from app.services.redis_service import redis_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup validation and graceful shutdown of infrastructure connections."""
    settings: Settings = app.state.settings
    logger.info(
        "Starting %s (env=%s, api_version=%s)",
        settings.APP_NAME,
        settings.APP_ENV,
        settings.API_VERSION,
    )

    db_manager.init(settings)
    redis_service.init(settings)

    try:
        yield
    finally:
        logger.info("Shutting down %s infrastructure connections", settings.APP_NAME)
        await redis_service.close()
        await db_manager.close()


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    configure_logging(log_level=settings.LOG_LEVEL, app_env=settings.APP_ENV)

    docs_url = "/docs" if settings.APP_ENV != "production" else None
    redoc_url = "/redoc" if settings.APP_ENV != "production" else None

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.API_VERSION,
        description="Cost-governed AI-powered HR reimbursement intelligence platform.",
        docs_url=docs_url,
        redoc_url=redoc_url,
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestIDMiddleware)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=settings.API_V1_PREFIX)

    return app


app = create_app()
