import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import HomePage from "@/app/page";

describe("System Health Landing Page", () => {
  it("renders the foundational shell and displays live health statuses", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/health")) {
        return new Response(
          JSON.stringify({
            success: true,
            request_id: "req-app-1",
            timestamp: "2026-12-10T12:00:00Z",
            data: {
              status: "healthy",
              app_name: "ReimburseIQ",
              api_version: "1.0.0",
              environment: "development",
              timestamp: "2026-12-10T12:00:00Z",
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }

      if (url.endsWith("/api/v1/health/database")) {
        return new Response(
          JSON.stringify({
            success: true,
            request_id: "req-db-1",
            timestamp: "2026-12-10T12:00:00Z",
            data: {
              service: "database",
              status: "healthy",
              latency_ms: 2.1,
              detail: "PostgreSQL connection verified via SELECT 1.",
              timestamp: "2026-12-10T12:00:00Z",
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }

      return new Response(
        JSON.stringify({
          success: true,
          request_id: "req-redis-1",
          timestamp: "2026-12-10T12:00:00Z",
          data: {
            service: "redis",
            status: "healthy",
            latency_ms: 0.9,
            detail: "Redis connection verified via PING.",
            timestamp: "2026-12-10T12:00:00Z",
          },
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    render(<HomePage />);

    expect(
      screen.getByRole("heading", { name: /System Health & Infrastructure Diagnostics/i })
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/PostgreSQL connection verified via SELECT 1/i)).toBeInTheDocument();
      expect(screen.getByText(/Redis connection verified via PING/i)).toBeInTheDocument();
    });

    fetchMock.mockRestore();
  });
});
