export type ServiceHealthState = "healthy" | "degraded" | "unhealthy";

export interface ApplicationHealthData {
  status: ServiceHealthState;
  app_name: string;
  api_version: string;
  environment: string;
  timestamp: string;
}

export interface DependencyHealthData {
  service: "database" | "redis";
  status: "healthy" | "unhealthy";
  latency_ms: number | null;
  detail: string;
  timestamp: string;
}

export interface SystemHealthSnapshot {
  application: {
    reachable: boolean;
    requestId: string | null;
    data: ApplicationHealthData | null;
    error: string | null;
  };
  database: {
    reachable: boolean;
    requestId: string | null;
    data: DependencyHealthData | null;
    error: string | null;
  };
  redis: {
    reachable: boolean;
    requestId: string | null;
    data: DependencyHealthData | null;
    error: string | null;
  };
  checkedAt: string;
}
