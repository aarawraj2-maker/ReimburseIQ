export class ApiClientError extends Error {
  public readonly statusCode: number | null;
  public readonly code: string;
  public readonly requestId: string | null;
  public readonly details?: unknown;

  constructor(
    message: string,
    options?: {
      statusCode?: number | null;
      code?: string;
      requestId?: string | null;
      details?: unknown;
    }
  ) {
    super(message);
    this.name = "ApiClientError";
    this.statusCode = options?.statusCode ?? null;
    this.code = options?.code ?? "API_CLIENT_ERROR";
    this.requestId = options?.requestId ?? null;
    this.details = options?.details;
  }
}

export function normalizeError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error;
  }
  if (error instanceof DOMException && error.name === "AbortError") {
    return new ApiClientError("The request timed out while waiting for the API server.", {
      code: "REQUEST_TIMEOUT",
    });
  }
  if (error instanceof TypeError) {
    return new ApiClientError("Unable to reach the backend API service.", {
      code: "NETWORK_ERROR",
      details: error.message,
    });
  }
  if (error instanceof Error) {
    return new ApiClientError(error.message, { code: "UNEXPECTED_ERROR" });
  }
  return new ApiClientError("An unknown error occurred.", { code: "UNKNOWN_ERROR" });
}
