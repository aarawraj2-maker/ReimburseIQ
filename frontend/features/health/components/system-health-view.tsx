"use client";

import { Database, RefreshCw, Server, Zap } from "lucide-react";

import { ErrorBanner } from "@/components/shared/error-banner";
import { LoadingState } from "@/components/shared/loading-state";
import { StatusBadge, type HealthVisualStatus } from "@/components/shared/status-badge";
import { Button } from "@/components/ui/button";
import { HealthCheckCard } from "@/features/health/components/health-check-card";
import { useHealthStatus } from "@/hooks/use-health-status";

function resolveOverallStatus(
  isLoading: boolean,
  appOk: boolean,
  dbOk: boolean,
  redisOk: boolean
): HealthVisualStatus {
  if (isLoading) return "loading";
  if (appOk && dbOk && redisOk) return "healthy";
  if (appOk || dbOk || redisOk) return "degraded";
  return "unhealthy";
}

export function SystemHealthView() {
  const { snapshot, error, isLoading, refresh } = useHealthStatus();

  const appState = snapshot?.application;
  const dbState = snapshot?.database;
  const redisState = snapshot?.redis;

  const overallStatus = resolveOverallStatus(
    isLoading && !snapshot,
    Boolean(appState?.reachable),
    Boolean(dbState?.reachable),
    Boolean(redisState?.reachable)
  );

  const hasConnectivityFailure =
    snapshot !== null &&
    (!snapshot.application.reachable ||
      !snapshot.database.reachable ||
      !snapshot.redis.reachable);

  return (
    <div className="space-y-6">
      <section className="flex flex-col justify-between gap-4 rounded-lg border border-slate-200 bg-white p-6 shadow-sm sm:flex-row sm:items-center">
        <div className="space-y-1.5">
          <div className="flex items-center gap-3">
            <h2 className="text-xl font-semibold tracking-tight text-slate-900">
              System Health &amp; Infrastructure Diagnostics
            </h2>
            <StatusBadge status={overallStatus} />
          </div>
          <p className="text-sm text-slate-600">
            Live verification of the FastAPI control plane, PostgreSQL connection pool, and Redis
            cache infrastructure.
          </p>
        </div>

        <Button
          onClick={() => void refresh()}
          disabled={isLoading}
          variant="default"
          className="shrink-0"
        >
          <RefreshCw className={`h-4 w-4 ${isLoading ? "animate-spin" : ""}`} />
          <span>{isLoading ? "Checking..." : "Re-run Checks"}</span>
        </Button>
      </section>

      {isLoading && !snapshot ? (
        <LoadingState message="Probing FastAPI, PostgreSQL, and Redis health endpoints..." />
      ) : null}

      {error ? <ErrorBanner title="Failed to Query Health Endpoints" message={error} /> : null}

      {hasConnectivityFailure && !error ? (
        <ErrorBanner
          title="One or more backing services are unreachable"
          message="Health endpoints accurately reflect live service reachability. Start PostgreSQL, Redis, and the FastAPI backend to achieve a fully healthy state."
        />
      ) : null}

      <section
        aria-label="Service health checks"
        className="grid gap-6 md:grid-cols-2 lg:grid-cols-3"
      >
        <HealthCheckCard
          title="Backend API"
          endpoint="GET /api/v1/health"
          description="FastAPI application liveness, version metadata, and request correlation."
          icon={Server}
          status={
            !snapshot
              ? "loading"
              : appState?.reachable
                ? "healthy"
                : "unhealthy"
          }
          detailMessage={
            appState?.reachable && appState.data
              ? `Application ${appState.data.app_name} is online.`
              : (appState?.error ?? "Awaiting response from FastAPI service.")
          }
          metadata={[
            {
              label: "Environment",
              value: appState?.data?.environment ?? "—",
              mono: true,
            },
            {
              label: "API Version",
              value: appState?.data?.api_version ?? "—",
              mono: true,
            },
            {
              label: "Request ID",
              value: appState?.requestId ?? "—",
              mono: true,
            },
          ]}
        />

        <HealthCheckCard
          title="PostgreSQL"
          endpoint="GET /api/v1/health/database"
          description="Async SQLAlchemy 2.0 connection pool probe via SELECT 1."
          icon={Database}
          status={
            !snapshot
              ? "loading"
              : dbState?.reachable
                ? "healthy"
                : "unhealthy"
          }
          detailMessage={
            dbState?.data?.detail ?? dbState?.error ?? "Awaiting database connectivity probe."
          }
          metadata={[
            {
              label: "Status",
              value: dbState?.data?.status ?? "unreachable",
              mono: true,
            },
            {
              label: "Latency",
              value:
                dbState?.data?.latency_ms !== null && dbState?.data?.latency_ms !== undefined
                  ? `${dbState.data.latency_ms} ms`
                  : "—",
              mono: true,
            },
            {
              label: "Request ID",
              value: dbState?.requestId ?? "—",
              mono: true,
            },
          ]}
        />

        <HealthCheckCard
          title="Redis Cache"
          endpoint="GET /api/v1/health/redis"
          description="Async Redis client connection verification via PING."
          icon={Zap}
          status={
            !snapshot
              ? "loading"
              : redisState?.reachable
                ? "healthy"
                : "unhealthy"
          }
          detailMessage={
            redisState?.data?.detail ?? redisState?.error ?? "Awaiting Redis connectivity probe."
          }
          metadata={[
            {
              label: "Status",
              value: redisState?.data?.status ?? "unreachable",
              mono: true,
            },
            {
              label: "Latency",
              value:
                redisState?.data?.latency_ms !== null && redisState?.data?.latency_ms !== undefined
                  ? `${redisState.data.latency_ms} ms`
                  : "—",
              mono: true,
            },
            {
              label: "Request ID",
              value: redisState?.requestId ?? "—",
              mono: true,
            },
          ]}
        />
      </section>

      {snapshot ? (
        <p className="text-right font-mono text-xs text-slate-400">
          Last verified: {new Date(snapshot.checkedAt).toLocaleString()}
        </p>
      ) : null}
    </div>
  );
}
