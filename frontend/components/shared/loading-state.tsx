import { Loader2 } from "lucide-react";

import { cn } from "@/lib/utils";

interface LoadingStateProps {
  message?: string;
  className?: string;
}

export function LoadingState({
  message = "Verifying service connectivity...",
  className,
}: LoadingStateProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={cn(
        "flex items-center gap-2.5 rounded-md border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600",
        className
      )}
    >
      <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
      <span>{message}</span>
    </div>
  );
}
