# ReimburseIQ API Design (Phase 1)

## 1. Versioning & Base Path

All API endpoints are versioned under `/api/v1` (configurable via `API_V1_PREFIX`).

- Local base URL: `http://localhost:8000/api/v1`
- Interactive OpenAPI docs (non-production): `/docs` and `/redoc`

## 2. Request & Response Conventions

### Correlation Header

Every request accepts an optional `X-Request-ID` header. If omitted, `RequestIDMiddleware` generates a UUID4 and returns `X-Request-ID` in both the response headers and the JSON body (`request_id`).

### Standard Success Envelope

```json
{
  "success": true,
  "data": {},
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-12-10T17:30:00.000000+00:00"
}
```

### Standard Error Envelope

All unhandled errors, validation failures (`422`), HTTP errors, and domain `AppException` instances are formatted by centralized exception handlers (`app/core/exceptions.py`):

```json
{
  "success": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "details": []
  },
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-12-10T17:30:00.000000+00:00"
}
```

## 3. Phase 1 Health Endpoints

### `GET /api/v1/health`

Verifies FastAPI application liveness.

- **200 OK**:
  ```json
  {
    "success": true,
    "data": {
      "status": "healthy",
      "app_name": "ReimburseIQ",
      "api_version": "1.0.0",
      "environment": "development",
      "timestamp": "2026-12-10T17:30:00Z"
    },
    "request_id": "...",
    "timestamp": "2026-12-10T17:30:00Z"
  }
  ```

### `GET /api/v1/health/database`

Actively probes PostgreSQL using `SELECT 1` through the async SQLAlchemy pool.

- **200 OK**: `data.status == "healthy"` with `latency_ms`.
- **503 Service Unavailable**: `success: false`, `data.status == "unhealthy"`, and failure detail when PostgreSQL is unreachable.

### `GET /api/v1/health/redis`

Actively probes Redis using `PING` through `RedisService`.

- **200 OK**: `data.status == "healthy"` with `latency_ms`.
- **503 Service Unavailable**: `success: false`, `data.status == "unhealthy"`, and failure detail when Redis is unreachable.
