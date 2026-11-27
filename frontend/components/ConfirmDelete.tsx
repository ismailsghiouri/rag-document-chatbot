"use client";

import { useEffect, useState } from "react";
import { Spinner, TrashIcon } from "@/components/icons";

/** A trash button asking for confirmation inline (no blocking browser dialog). */
export function ConfirmDelete({
  label,
  onConfirm,
  className = "",
}: {
  /** What is deleted, for screen readers: "Supprimer « doc.pdf »". */
  label: string;
  onConfirm: () => Promise<unknown>;
  className?: string;
}) {
  const [state, setState] = useState<"idle" | "confirm" | "deleting">("idle");

  // The confirmation expires on its own, so a stray click later does not delete.
  useEffect(() => {
    if (state !== "confirm") return;
    const timer = window.setTimeout(() => setState("idle"), 4000);
    return () => window.clearTimeout(timer);
  }, [state]);

  if (state === "deleting") {
    return (
      <span className={`p-1.5 text-slate-400 ${className}`} role="status" aria-label="Suppression…">
        <Spinner />
      </span>
    );
  }

  if (state === "confirm") {
    return (
      <span className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          onClick={async (e) => {
            e.stopPropagation();
            setState("deleting");
            await onConfirm();
            setState("idle");
          }}
          className="rounded-md bg-red-600 px-2 py-1 text-xs font-medium text-white hover:bg-red-700"
        >
          Supprimer
        </button>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            setState("idle");
          }}
          className="rounded-md px-2 py-1 text-xs text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          Annuler
        </button>
      </span>
    );
  }

  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        setState("confirm");
      }}
      className={`shrink-0 rounded-md p-1.5 text-slate-400 transition hover:bg-red-50 hover:text-red-600 focus-visible:opacity-100 dark:hover:bg-red-950/50 dark:hover:text-red-400 ${className}`}
      aria-label={label}
      title={label}
    >
      <TrashIcon className="h-4 w-4" />
    </button>
  );
}
