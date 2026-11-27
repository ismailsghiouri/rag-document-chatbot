"use client";

import { useEffect, useState } from "react";
import { ApiError, getHealth } from "@/lib/api";

type Status =
  | { kind: "loading" }
  | { kind: "ok" }
  | { kind: "degraded" }
  | { kind: "error"; message: string };

const LABELS: Record<Status["kind"], string> = {
  loading: "Vérification du serveur…",
  ok: "Serveur opérationnel",
  degraded: "Base de données indisponible",
  error: "Serveur injoignable",
};

const DOT_COLORS: Record<Status["kind"], string> = {
  loading: "bg-slate-400",
  ok: "bg-emerald-500",
  degraded: "bg-amber-500",
  error: "bg-red-500",
};

const REFRESH_INTERVAL_MS = 30_000;

export function BackendStatus() {
  const [status, setStatus] = useState<Status>({ kind: "loading" });

  useEffect(() => {
    const check = () =>
      getHealth()
        .then((health) => setStatus({ kind: health.status === "ok" ? "ok" : "degraded" }))
        .catch((error: unknown) =>
          setStatus({
            kind: "error",
            message: error instanceof ApiError ? error.message : "Erreur inattendue.",
          }),
        );
    void check();
    const timer = window.setInterval(() => void check(), REFRESH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <div
      className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400"
      role="status"
      title={status.kind === "error" ? status.message : undefined}
    >
      <span className={`h-2 w-2 rounded-full ${DOT_COLORS[status.kind]}`} aria-hidden />
      <span>{LABELS[status.kind]}</span>
    </div>
  );
}
