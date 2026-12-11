import { CheckCircle2, AlertTriangle, XCircle, Loader2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";

export type HealthVisualStatus = "healthy" | "degraded" | "unhealthy" | "loading";

interface StatusBadgeProps {
  status: HealthVisualStatus;
  label?: string;
}

export function StatusBadge({ status, label }: StatusBadgeProps) {
  if (status === "loading") {
    return (
      <Badge variant="neutral" className="gap-1.5">
        <Loader2 className="h-3 w-3 animate-spin" />
        <span>{label ?? "Checking"}</span>
      </Badge>
    );
  }

  if (status === "healthy") {
    return (
      <Badge variant="success" className="gap-1.5">
        <CheckCircle2 className="h-3 w-3" />
        <span>{label ?? "Healthy"}</span>
      </Badge>
    );
  }

  if (status === "degraded") {
    return (
      <Badge variant="warning" className="gap-1.5">
        <AlertTriangle className="h-3 w-3" />
        <span>{label ?? "Degraded"}</span>
      </Badge>
    );
  }

  return (
    <Badge variant="destructive" className="gap-1.5">
      <XCircle className="h-3 w-3" />
      <span>{label ?? "Unhealthy"}</span>
    </Badge>
  );
}
