import { getFrontendEnv } from "@/lib/env";
import { ApiClientError, normalizeError } from "@/lib/errors";
import type { ApiErrorResponse, ApiResponse } from "@/types/api";

export interface RequestOptions extends Omit<RequestInit, "body"> {
  body?: unknown;
  timeoutMs?: number;
  allowStatusCodes?: number[];
}

export interface ApiClientConfig {
  baseUrl?: string;
  apiPrefix?: string;
  defaultTimeoutMs?: number;
}

export class ApiClient {
  private readonly baseUrl: string;
  private readonly apiPrefix: string;
  private readonly defaultTimeoutMs: number;

  constructor(config?: ApiClientConfig) {
    const env = getFrontendEnv();
    this.baseUrl = (config?.baseUrl ?? env.apiBaseUrl).replace(/\/+$/, "");
    this.apiPrefix = config?.apiPrefix ?? env.apiV1Prefix;
    this.defaultTimeoutMs = config?.defaultTimeoutMs ?? 8000;
  }

  public getResolvedBaseUrl(): string {
    return `${this.baseUrl}${this.apiPrefix}`;
  }

  public async request<T>(path: string, options: RequestOptions = {}): Promise<ApiResponse<T>> {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    const url = `${this.baseUrl}${this.apiPrefix}${normalizedPath}`;

    const controller = new AbortController();
    const timeoutMs = options.timeoutMs ?? this.defaultTimeoutMs;
    const timeoutHandle = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const headers = new Headers(options.headers);
      if (!headers.has("Accept")) {
        headers.set("Accept", "application/json");
      }
      if (options.body !== undefined && !headers.has("Content-Type")) {
        headers.set("Content-Type", "application/json");
      }

      const response = await fetch(url, {
        ...options,
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: controller.signal,
        cache: "no-store",
      });

      const requestId = response.headers.get("X-Request-ID");
      const contentType = response.headers.get("content-type") ?? "";
      const isJson = contentType.includes("application/json");
      const payload = isJson ? ((await response.json()) as unknown) : null;

      const isAllowedStatus = options.allowStatusCodes?.includes(response.status) ?? false;
      if (!response.ok && !isAllowedStatus) {
        if (payload && typeof payload === "object" && "error" in payload) {
          const errBody = payload as ApiErrorResponse;
          throw new ApiClientError(errBody.error.message, {
            statusCode: response.status,
            code: errBody.error.code,
            requestId: errBody.request_id ?? requestId,
            details: errBody.error.details,
          });
        }
        throw new ApiClientError(`Request failed with HTTP ${response.status}`, {
          statusCode: response.status,
          code: `HTTP_${response.status}`,
          requestId,
          details: payload,
        });
      }

      if (!payload || typeof payload !== "object" || !("data" in payload)) {
        throw new ApiClientError("Malformed JSON envelope received from API.", {
          statusCode: response.status,
          code: "INVALID_ENVELOPE",
          requestId,
        });
      }

      return payload as ApiResponse<T>;
    } catch (error) {
      throw normalizeError(error);
    } finally {
      clearTimeout(timeoutHandle);
    }
  }

  public get<T>(path: string, options?: RequestOptions): Promise<ApiResponse<T>> {
    return this.request<T>(path, { ...options, method: "GET" });
  }
}

export const apiClient = new ApiClient();
