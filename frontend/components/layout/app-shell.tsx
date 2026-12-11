import type { ReactNode } from "react";

import { Header } from "@/components/layout/header";
import { Sidebar } from "@/components/layout/sidebar";
import { getFrontendEnv } from "@/lib/env";

interface AppShellProps {
  children: ReactNode;
}

export function AppShell({ children }: AppShellProps) {
  const { appName } = getFrontendEnv();

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <Sidebar appName={appName} />
      <div className="flex min-w-0 flex-1 flex-col">
        <Header appName={appName} />
        <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-8">{children}</main>
      </div>
    </div>
  );
}
