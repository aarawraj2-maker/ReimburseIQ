# ReimburseIQ Architecture (Phase 1)

## 1. High-Level Separation of Concerns

ReimburseIQ follows a strict monorepo boundary separating presentation, domain/API orchestration, and infrastructure:

```text
+-----------------------+        HTTP/JSON + X-Request-ID        +------------------------+
|  Next.js App Router   |  ----------------------------------->  |    FastAPI Backend     |
|  (frontend/, :3000)   |  <-----------------------------------  |    (backend/, :8000)   |
+-----------------------+                                        +-----------+------------+
                                                                             |
                                                     +-----------------------+-----------------------+
                                                     |                                               |
                                                     v                                               v
                                        +-------------------------+                     +-------------------------+
                                        |   PostgreSQL 16 (:5432) |                     |     Redis 7 (:6379)     |
                                        |   Async SQLAlchemy 2.0  |                     |   redis.asyncio pool    |
                                        +-------------------------+                     +-------------------------+
```

- **Frontend (`frontend/`)**: Strict TypeScript, React 19, Next.js App Router, Tailwind CSS, and shadcn/ui components. Features are isolated under `features/`, cross-cutting UI under `components/`, typed data transport under `services/`, and environment/error/loading helpers under `lib/`.
- **Backend (`backend/`)**: Modular FastAPI architecture organized by responsibility (`core/`, `middleware/`, `db/`, `models/`, `schemas/`, `repositories/`, `services/`, `api/v1/`).

## 2. Backend Lifecycle & Middleware Pipeline

1. **Configuration Validation (`app/core/config.py`)**: `Settings(BaseSettings)` validates required environment variables (`SECRET_KEY`, `DATABASE_URL`, `REDIS_URL`, `CORS_ORIGINS`, pool settings) on startup before accepting traffic.
2. **Request Correlation (`app/middleware/request_id.py`)**: Reads `X-Request-ID` or generates a UUID4, binds it to a `ContextVar` consumed by structured log formatters (`app/core/logging.py`), and echoes `X-Request-ID` in response headers.
3. **CORS Middleware**: Restricts cross-origin access to `CORS_ORIGINS` and exposes `X-Request-ID` to browser clients.
4. **Centralized Exception Handling (`app/core/exceptions.py`)**: Converts `AppException`, `RequestValidationError`, `HTTPException`, and unexpected exceptions into a uniform JSON error envelope without leaking internal stack traces.
5. **Lifespan Management (`app/main.py`)**: Initializes `DatabaseManager` and `RedisService` on startup and disposes connection pools cleanly on shutdown.

## 3. Database & Redis Connectivity

- **PostgreSQL (`app/db/session.py`)**: Async SQLAlchemy 2.0 engine configured with `pool_pre_ping=True`, `pool_size`, `max_overflow`, `pool_timeout`, and `pool_recycle`. Transaction-safe session injection (`get_db_session`) commits on clean completion and rolls back on exceptions.
- **Redis (`app/services/redis_service.py`)**: Independent `RedisService` encapsulating `redis.asyncio.Redis` connection pooling, timeouts, `PING` health probes, and basic key/value operations (`get`, `set`, `delete`).

## 4. API Communication Pattern

- Browser clients communicate with FastAPI via `ApiClient` (`frontend/services/api-client.ts`), which attaches `Accept: application/json`, enforces request timeouts via `AbortController`, and normalizes error payloads into `ApiClientError`.
- Backend responses follow `ApiResponse[T]` (`success`, `data`, `request_id`, `timestamp`) or `ErrorResponse` (`success: false`, `error`, `request_id`, `timestamp`).

## 5. Future AI Integration Points (Phase 2+)

Phase 1 intentionally omits AI model calls, RAG, semantic caching, and claim workflows, while reserving clean extension seams:

- **Configuration placeholders** in `.env.example` and `Settings` (`AI_GOVERNANCE_ENABLED`, `AI_DEFAULT_PROVIDER`, `AI_FALLBACK_PROVIDER`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `AI_MONTHLY_BUDGET_USD`, `AI_SEMANTIC_CACHE_TTL_SECONDS`).
- **Redis abstraction** (`RedisService`) ready to host semantic caching, rate limiting, and cost-budget counters.
- **Repository & Service directories** (`app/repositories/`, `app/services/`) ready for policy ingestion, five-tier AI routing, and reimbursement claim workflows.
