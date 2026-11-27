"use client";

import { useEffect, useRef } from "react";
import { ChevronLeftIcon, ChevronRightIcon, CloseIcon, FileIcon } from "@/components/icons";
import { formatPages } from "@/lib/citations";
import type { SourceResponse } from "@/lib/api";

/**
 * The extract behind a citation: document, page(s) and text.
 *
 * A side column on large screens (the answer stays readable next to it), a sheet over the
 * chat below that.
 */
export function SourcePanel({
  sources,
  number,
  onSelect,
  onClose,
}: {
  /** All the sources of the answer, to move between them. */
  sources: SourceResponse[];
  number: number;
  onSelect: (number: number) => void;
  onClose: () => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const index = sources.findIndex((s) => s.number === number);
  const source = sources[index];
  const previous = sources[index - 1];
  const next = sources[index + 1];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => closeRef.current?.focus(), []);

  if (!source) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-40 bg-slate-950/40 backdrop-blur-[1px] lg:hidden"
        onClick={onClose}
        aria-hidden
      />
      <aside
        role="dialog"
        aria-label={`Source ${source.number}`}
        className="fixed inset-x-0 bottom-0 z-50 flex max-h-[85dvh] flex-col rounded-t-2xl border-slate-200 bg-white shadow-2xl sm:inset-y-0 sm:left-auto sm:right-0 sm:max-h-none sm:w-[26rem] sm:rounded-none sm:border-l lg:static lg:z-auto lg:w-[24rem] lg:shrink-0 lg:shadow-none xl:w-[28rem] dark:border-slate-800 dark:bg-slate-900"
      >
        <header className="flex items-center gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <h2 className="flex-1 text-sm font-semibold">Source</h2>
          <div className="flex items-center gap-0.5" role="tablist" aria-label="Sources de la réponse">
            {sources.map((s) => (
              <button
                key={s.number}
                type="button"
                role="tab"
                aria-selected={s.number === number}
                onClick={() => onSelect(s.number)}
                className={`h-7 min-w-7 rounded-md px-1.5 text-xs font-semibold tabular-nums transition ${
                  s.number === number
                    ? "bg-indigo-600 text-white"
                    : s.cited
                      ? "text-indigo-700 hover:bg-indigo-50 dark:text-indigo-300 dark:hover:bg-indigo-950/60"
                      : "text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
                }`}
                title={s.cited ? "Citée dans la réponse" : "Consultée, non citée"}
              >
                {s.number}
              </button>
            ))}
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            className="ml-1 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-slate-100"
            aria-label="Fermer la source"
          >
            <CloseIcon className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 overflow-y-auto p-4">
          <div className="flex items-start gap-3">
            <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-red-50 text-red-600 dark:bg-red-950/40 dark:text-red-400">
              <FileIcon className="h-5 w-5" />
            </span>
            <div className="min-w-0">
              <p className="break-words font-medium" title={source.filename}>
                {source.filename}
              </p>
              <p className="text-sm text-slate-500 dark:text-slate-400">
                {source.page_start === source.page_end
                  ? `Page ${source.page_start}`
                  : `Pages ${source.page_start} à ${source.page_end}`}
                {!source.cited && " · consultée, non citée"}
              </p>
            </div>
          </div>

          <figure className="mt-4">
            <figcaption className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Extrait [{source.number}] — {formatPages(source.page_start, source.page_end)}
            </figcaption>
            <blockquote className="whitespace-pre-wrap break-words rounded-lg border-l-4 border-indigo-500 bg-slate-50 p-3 text-[15px] leading-relaxed text-slate-800 dark:bg-slate-800/60 dark:text-slate-200">
              {source.excerpt}
            </blockquote>
          </figure>
        </div>

        <footer className="flex items-center justify-between border-t border-slate-200 px-4 py-2.5 text-sm dark:border-slate-800">
          <button
            type="button"
            disabled={!previous}
            onClick={() => previous && onSelect(previous.number)}
            className="flex items-center gap-1 rounded-lg px-2 py-1 text-slate-600 hover:bg-slate-100 disabled:invisible dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <ChevronLeftIcon className="h-4 w-4" /> Précédente
          </button>
          <span className="text-xs text-slate-500 tabular-nums">
            {index + 1} / {sources.length}
          </span>
          <button
            type="button"
            disabled={!next}
            onClick={() => next && onSelect(next.number)}
            className="flex items-center gap-1 rounded-lg px-2 py-1 text-slate-600 hover:bg-slate-100 disabled:invisible dark:text-slate-300 dark:hover:bg-slate-800"
          >
            Suivante <ChevronRightIcon className="h-4 w-4" />
          </button>
        </footer>
      </aside>
    </>
  );
}
