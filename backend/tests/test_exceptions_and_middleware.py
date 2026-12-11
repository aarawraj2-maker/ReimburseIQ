"""Tests for centralized exception handlers and RequestID middleware."""

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from app.core.exceptions import AppException, ServiceUnavailableError


@pytest.mark.asyncio
async def test_request_id_propagates_or_generates(client: AsyncClient) -> None:
    custom_id = "req-custom-12345"
    response = await client.get("/api/v1/health", headers={"X-Request-ID": custom_id})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == custom_id
    assert response.json()["request_id"] == custom_id


@pytest.mark.asyncio
async def test_centralized_exception_handling_returns_structured_envelope(
    test_app: FastAPI,
) -> None:
    @test_app.get("/api/v1/_test/app-error")
    async def raise_app_error() -> None:
        raise AppException("Simulated domain failure", code="SIMULATED_ERROR", status_code=400)

    @test_app.get("/api/v1/_test/service-error")
    async def raise_service_error() -> None:
        raise ServiceUnavailableError("Downstream offline")

    @test_app.get("/api/v1/_test/unhandled-error")
    async def raise_unhandled_error() -> None:
        raise RuntimeError("Sensitive internal trace")

    transport = ASGITransport(app=test_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as raw_client:
        res_app = await raw_client.get("/api/v1/_test/app-error")
        assert res_app.status_code == 400
        body_app = res_app.json()
        assert body_app["success"] is False
        assert body_app["error"]["code"] == "SIMULATED_ERROR"
        assert body_app["error"]["message"] == "Simulated domain failure"
        assert body_app["request_id"] == res_app.headers["X-Request-ID"]

        res_svc = await raw_client.get("/api/v1/_test/service-error")
        assert res_svc.status_code == 503
        assert res_svc.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

        res_unhandled = await raw_client.get("/api/v1/_test/unhandled-error")
        assert res_unhandled.status_code == 500
        body_unhandled = res_unhandled.json()
        assert body_unhandled["success"] is False
        assert body_unhandled["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert "Sensitive internal trace" not in body_unhandled["error"]["message"]
