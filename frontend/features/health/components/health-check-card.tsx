import type { LucideIcon } from "lucide-react";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { StatusBadge, type HealthVisualStatus } from "@/components/shared/status-badge";

interface MetadataRow {
  label: string;
  value: string;
  mono?: boolean;
}

interface HealthCheckCardProps {
  title: string;
  endpoint: string;
  description: string;
  icon: LucideIcon;
  status: HealthVisualStatus;
  detailMessage: string;
  metadata: MetadataRow[];
}

export function HealthCheckCard({
  title,
  endpoint,
  description,
  icon: Icon,
  status,
  detailMessage,
  metadata,
}: HealthCheckCardProps) {
  return (
    <Card className="flex flex-col justify-between">
      <CardHeader className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-md border border-slate-200 bg-slate-50 text-navy-900">
              <Icon className="h-4 w-4" />
            </div>
            <div>
              <CardTitle>{title}</CardTitle>
              <p className="mt-0.5 font-mono text-xs text-slate-500">{endpoint}</p>
            </div>
          </div>
          <StatusBadge status={status} />
        </div>
        <CardDescription>{description}</CardDescription>
      </CardHeader>

      <CardContent className="space-y-4">
        <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
          {detailMessage}
        </div>

        <dl className="space-y-2 text-xs">
          {metadata.map((row) => (
            <div key={row.label} className="flex items-center justify-between gap-4">
              <dt className="text-slate-500">{row.label}</dt>
              <dd
                className={
                  row.mono
                    ? "truncate font-mono text-slate-800"
                    : "truncate font-medium text-slate-800"
                }
              >
                {row.value}
              </dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  );
}
