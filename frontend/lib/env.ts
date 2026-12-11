export interface FrontendEnv {
  appName: string;
  apiBaseUrl: string;
  apiV1Prefix: string;
}

const DEFAULT_API_URL = "http://localhost:8000";
const DEFAULT_APP_NAME = "ReimburseIQ";

function normalizeBaseUrl(rawUrl: string | undefined): string {
  const candidate = (rawUrl ?? DEFAULT_API_URL).trim();
  if (!candidate) {
    return DEFAULT_API_URL;
  }
  return candidate.replace(/\/+$/, "");
}

export function getFrontendEnv(): FrontendEnv {
  const apiBaseUrl = normalizeBaseUrl(process.env.NEXT_PUBLIC_API_URL);
  const appName = (process.env.NEXT_PUBLIC_APP_NAME ?? DEFAULT_APP_NAME).trim() || DEFAULT_APP_NAME;

  return {
    appName,
    apiBaseUrl,
    apiV1Prefix: "/api/v1",
  };
}
