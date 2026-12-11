"use client";

import { Activity, Layers, ShieldCheck } from "lucide-react";
import Link from "next/link";

import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";

interface SidebarProps {
  appName: string;
}

export function Sidebar({ appName }: SidebarProps) {
  return (
    <aside className="hidden w-64 shrink-0 flex-col bg-navy-900 text-slate-100 lg:flex">
      <div className="flex h-16 items-center gap-3 px-6">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-indigo-600 text-white shadow-sm">
          <ShieldCheck className="h-4 w-4" />
        </div>
        <div className="flex flex-col">
          <span className="text-sm font-semibold tracking-tight text-white">{appName}</span>
          <span className="text-[11px] font-medium text-slate-400">HR Expense Intelligence</span>
        </div>
      </div>

      <Separator className="bg-slate-800" />

      <nav aria-label="Primary navigation" className="flex-1 space-y-6 px-4 py-6">
        <div className="space-y-1.5">
          <p className="px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Platform Foundation
          </p>
          <Link
            href="/"
            className="flex items-center justify-between rounded-md bg-slate-800/80 px-3 py-2 text-sm font-medium text-white transition-colors"
          >
            <span className="flex items-center gap-2.5">
              <Activity className="h-4 w-4 text-indigo-400" />
              System Health
            </span>
            <Badge
              variant="default"
              className="border-indigo-500/40 bg-indigo-500/20 text-[10px] text-indigo-200"
            >
              Active
            </Badge>
          </Link>
        </div>

        <div className="space-y-1.5">
          <p className="px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            Upcoming Modules
          </p>
          <div className="flex items-center gap-2.5 rounded-md px-3 py-2 text-sm text-slate-500">
            <Layers className="h-4 w-4" />
            <span>Phase 2+ Modules Pending</span>
          </div>
        </div>
      </nav>

      <div className="border-t border-slate-800 px-6 py-4">
        <p className="text-xs text-slate-400">Phase 1 · Infrastructure Shell</p>
      </div>
    </aside>
  );
}
