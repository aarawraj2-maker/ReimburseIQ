"""Pydantic schemas for system and infrastructure health endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthStatusPayload(BaseModel):
    """Core application health payload."""

    status: Literal["healthy", "degraded", "unhealthy"]
    app_name: str
    api_version: str
    environment: str
    timestamp: datetime


class DependencyHealthPayload(BaseModel):
    """Backing service health payload (PostgreSQL, Redis)."""

    service: Literal["database", "redis"]
    status: Literal["healthy", "unhealthy"]
    latency_ms: float | None = None
    detail: str
    timestamp: datetime
