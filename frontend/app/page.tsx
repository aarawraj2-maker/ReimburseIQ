import { AppShell } from "@/components/layout/app-shell";
import { SystemHealthView } from "@/features/health/components/system-health-view";

export default function HomePage() {
  return (
    <AppShell>
      <SystemHealthView />
    </AppShell>
  );
}
