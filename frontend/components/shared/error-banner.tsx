import { AlertCircle } from "lucide-react";

import { cn } from "@/lib/utils";

interface ErrorBannerProps {
  title?: string;
  message: string;
  className?: string;
}

export function ErrorBanner({
  title = "Service Diagnostic Notice",
  message,
  className,
}: ErrorBannerProps) {
  return (
    <div
      role="alert"
      className={cn(
        "flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900",
        className
      )}
    >
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
      <div className="space-y-0.5">
        <p className="font-medium">{title}</p>
        <p className="text-rose-700">{message}</p>
      </div>
    </div>
  );
}
