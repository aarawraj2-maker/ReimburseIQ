import { afterEach, describe, expect, it, vi } from "vitest";

import { getFrontendEnv } from "@/lib/env";
import { ApiClientError } from "@/lib/errors";
import { ApiClient } from "@/services/api-client";

describe("Frontend API Client & Configuration", () => {
  const originalEnv = process.env.NEXT_PUBLIC_API_URL;

  afterEach(() => {
    process.env.NEXT_PUBLIC_API_URL = originalEnv;
    vi.restoreAllMocks();
  });

  it("resolves environment-based API URL and strips trailing slash", () => {
    process.env.NEXT_PUBLIC_API_URL = "https://api.reimburseiq.local/";
    const env = getFrontendEnv();
    expect(env.apiBaseUrl).toBe("https://api.reimburseiq.local");

    const client = new ApiClient();
    expect(client.getResolvedBaseUrl()).toBe("https://api.reimburseiq.local/api/v1");
  });

  it("normalizes structured backend error payloads into ApiClientError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          success: false,
          error: {
            code: "SERVICE_UNAVAILABLE",
            message: "Database offline",
            details: null,
          },
          request_id: "req-err-1",
          timestamp: new Date().toISOString(),
        }),
        {
          status: 503,
          headers: {
            "content-type": "application/json",
            "X-Request-ID": "req-err-1",
          },
        }
      )
    );

    const client = new ApiClient({ baseUrl: "http://localhost:8000" });
    await expect(client.get("/health/database")).rejects.toMatchObject({
      name: "ApiClientError",
      code: "SERVICE_UNAVAILABLE",
      message: "Database offline",
      statusCode: 503,
      requestId: "req-err-1",
    } satisfies Partial<ApiClientError>);
  });
});
