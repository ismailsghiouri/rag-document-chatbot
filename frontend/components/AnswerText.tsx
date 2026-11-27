"use client";

import { Fragment, type ReactNode } from "react";
import { splitCitations } from "@/lib/citations";
import type { SourceResponse } from "@/lib/api";

/** The answer text, with each `[n]` marker turned into a button opening source n. */
export function AnswerText({
  text,
  sources,
  activeNumber,
  onCite,
}: {
  text: string;
  /** Null while the answer streams: markers are shown but not clickable yet. */
  sources: SourceResponse[] | null;
  activeNumber: number | null;
  onCite: (number: number) => void;
}) {
  return (
    <>
      {splitCitations(text).map((segment, i) =>
        segment.kind === "text" ? (
          <Fragment key={i}>{renderBold(segment.text)}</Fragment>
        ) : (
          <span key={i} className="whitespace-nowrap">
            {segment.numbers.map((number) => {
              const source = sources?.find((s) => s.number === number);
              return (
                <CitationButton
                  key={number}
                  number={number}
                  source={source}
                  active={number === activeNumber}
                  onClick={() => onCite(number)}
                />
              );
            })}
          </span>
        ),
      )}
    </>
  );
}

function CitationButton({
  number,
  source,
  active,
  onClick,
}: {
  number: number;
  source: SourceResponse | undefined;
  active: boolean;
  onClick: () => void;
}) {
  const base =
    "mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md px-1 align-middle text-[11px] font-semibold tabular-nums";
  if (!source) {
    return <span className={`${base} bg-slate-200 text-slate-500 dark:bg-slate-700 dark:text-slate-400`}>{number}</span>;
  }
  return (
    <button
      type="button"
      onClick={onClick}
      title={`${source.filename}, p. ${source.page_start}`}
      aria-label={`Source ${number} : ${source.filename}, page ${source.page_start}`}
      className={`${base} transition ${
        active
          ? "bg-indigo-600 text-white"
          : "bg-indigo-100 text-indigo-700 hover:bg-indigo-600 hover:text-white dark:bg-indigo-500/20 dark:text-indigo-300 dark:hover:bg-indigo-500 dark:hover:text-white"
      }`}
    >
      {number}
    </button>
  );
}

/** `**bold**` is the one Markdown construct models use constantly; the rest stays plain text. */
function renderBold(text: string): ReactNode[] {
  return text.split(/\*\*([^*\n]+)\*\*/g).map((part, i) =>
    i % 2 === 1 ? (
      <strong key={i} className="font-semibold">
        {part}
      </strong>
    ) : (
      part
    ),
  );
}
