"use client";

import { useCallback, useEffect } from "react";

import { useAsyncAction } from "@/hooks/use-async-action";
import { fetchSystemHealth } from "@/services/health-service";
import type { SystemHealthSnapshot } from "@/types/health";

export function useHealthStatus() {
  const { data, error, isLoading, status, run } = useAsyncAction<SystemHealthSnapshot>();

  const refresh = useCallback(() => {
    return run(() => fetchSystemHealth());
  }, [run]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return {
    snapshot: data,
    error,
    isLoading,
    status,
    refresh,
  };
}
