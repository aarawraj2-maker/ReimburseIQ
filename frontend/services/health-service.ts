import { normalizeError } from "@/lib/errors";
import { apiClient, ApiClient } from "@/services/api-client";
import type {
  ApplicationHealthData,
  DependencyHealthData,
  SystemHealthSnapshot,
} from "@/types/health";

export async function fetchSystemHealth(
  client: ApiClient = apiClient
): Promise<SystemHealthSnapshot> {
  const [appRes, dbRes, redisRes] = await Promise.allSettled([
    client.get<ApplicationHealthData>("/health"),
    client.get<DependencyHealthData>("/health/database", {
      allowStatusCodes: [503],
    }),
    client.get<DependencyHealthData>("/health/redis", {
      allowStatusCodes: [503],
    }),
  ]);

  const application =
    appRes.status === "fulfilled"
      ? {
          reachable: true,
          requestId: appRes.value.request_id,
          data: appRes.value.data,
          error: null,
        }
      : {
          reachable: false,
          requestId: null,
          data: null,
          error: normalizeError(appRes.reason).message,
        };

  const database =
    dbRes.status === "fulfilled"
      ? {
          reachable: dbRes.value.data.status === "healthy",
          requestId: dbRes.value.request_id,
          data: dbRes.value.data,
          error: dbRes.value.data.status === "healthy" ? null : dbRes.value.data.detail,
        }
      : {
          reachable: false,
          requestId: null,
          data: null,
          error: normalizeError(dbRes.reason).message,
        };

  const redis =
    redisRes.status === "fulfilled"
      ? {
          reachable: redisRes.value.data.status === "healthy",
          requestId: redisRes.value.request_id,
          data: redisRes.value.data,
          error: redisRes.value.data.status === "healthy" ? null : redisRes.value.data.detail,
        }
      : {
          reachable: false,
          requestId: null,
          data: null,
          error: normalizeError(redisRes.reason).message,
        };

  return {
    application,
    database,
    redis,
    checkedAt: new Date().toISOString(),
  };
}
