"""Health check endpoints for application, PostgreSQL, and Redis."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.logging import request_id_ctx_var
from app.db.session import db_manager
from app.schemas.common import ApiResponse
from app.schemas.health import DependencyHealthPayload, HealthStatusPayload
from app.services.redis_service import RedisService, get_redis_service

router = APIRouter(prefix="/health", tags=["Health"])


def _resolve_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None) or request_id_ctx_var.get()


@router.get(
    "",
    response_model=ApiResponse[HealthStatusPayload],
    status_code=status.HTTP_200_OK,
    summary="Application health check",
)
async def get_application_health(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ApiResponse[HealthStatusPayload]:
    """Return application liveness metadata."""
    now = datetime.now(timezone.utc)
    payload = HealthStatusPayload(
        status="healthy",
        app_name=settings.APP_NAME,
        api_version=settings.API_VERSION,
        environment=settings.APP_ENV,
        timestamp=now,
    )
    return ApiResponse(
        success=True,
        data=payload,
        request_id=_resolve_request_id(request),
        timestamp=now,
    )


@router.get(
    "/database",
    response_model=ApiResponse[DependencyHealthPayload],
    summary="PostgreSQL connectivity health check",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Database is unreachable or failed verification.",
            "model": ApiResponse[DependencyHealthPayload],
        }
    },
)
async def get_database_health(request: Request) -> JSONResponse:
    """Verify active PostgreSQL connectivity using SELECT 1."""
    now = datetime.now(timezone.utc)
    result = await db_manager.check_health()
    payload = DependencyHealthPayload(
        service="database",
        status="healthy" if result.healthy else "unhealthy",
        latency_ms=result.latency_ms,
        detail=result.detail,
        timestamp=now,
    )
    envelope = ApiResponse(
        success=result.healthy,
        data=payload,
        request_id=_resolve_request_id(request),
        timestamp=now,
    )
    http_status = status.HTTP_200_OK if result.healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=envelope.model_dump(mode="json"))


@router.get(
    "/redis",
    response_model=ApiResponse[DependencyHealthPayload],
    summary="Redis connectivity health check",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Redis is unreachable or failed verification.",
            "model": ApiResponse[DependencyHealthPayload],
        }
    },
)
async def get_redis_health(
    request: Request,
    redis: RedisService = Depends(get_redis_service),
) -> JSONResponse:
    """Verify active Redis connectivity using PING."""
    now = datetime.now(timezone.utc)
    result = await redis.check_health()
    payload = DependencyHealthPayload(
        service="redis",
        status="healthy" if result.healthy else "unhealthy",
        latency_ms=result.latency_ms,
        detail=result.detail,
        timestamp=now,
    )
    envelope = ApiResponse(
        success=result.healthy,
        data=payload,
        request_id=_resolve_request_id(request),
        timestamp=now,
    )
    http_status = status.HTTP_200_OK if result.healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=envelope.model_dump(mode="json"))
