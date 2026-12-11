"use client";

import { Settings2, ShieldCheck } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { getFrontendEnv } from "@/lib/env";

interface HeaderProps {
  appName: string;
}

export function Header({ appName }: HeaderProps) {
  const env = getFrontendEnv();

  return (
    <header className="flex h-16 items-center justify-between border-b border-slate-200 bg-white px-6">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-navy-900 text-white lg:hidden">
          <ShieldCheck className="h-4 w-4" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold text-slate-900">{appName} Control Plane</h1>
            <Badge variant="neutral">Phase 1</Badge>
          </div>
          <p className="text-xs text-slate-500">
            Enterprise Architecture &amp; Infrastructure Health
          </p>
        </div>
      </div>

      <Dialog>
        <DialogTrigger asChild>
          <Button variant="outline" size="sm">
            <Settings2 className="h-3.5 w-3.5" />
            <span>API Config</span>
          </Button>
        </DialogTrigger>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Frontend API Configuration</DialogTitle>
            <DialogDescription>
              Active environment settings resolved by the centralized Next.js API client.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4 pt-2">
            <div className="space-y-1.5">
              <label
                htmlFor="resolved-api-url"
                className="text-xs font-medium uppercase tracking-wide text-slate-500"
              >
                Backend Base URL (NEXT_PUBLIC_API_URL)
              </label>
              <Input
                id="resolved-api-url"
                readOnly
                value={env.apiBaseUrl}
                className="font-mono text-xs text-slate-700"
              />
            </div>
            <div className="space-y-1.5">
              <label
                htmlFor="resolved-api-prefix"
                className="text-xs font-medium uppercase tracking-wide text-slate-500"
              >
                API Version Prefix
              </label>
              <Input
                id="resolved-api-prefix"
                readOnly
                value={env.apiV1Prefix}
                className="font-mono text-xs text-slate-700"
              />
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </header>
  );
}
