"use client";

import { useEffect, useRef, useState } from "react";
import { AnswerText } from "@/components/AnswerText";
import { AlertIcon, ChevronRightIcon, SparkIcon } from "@/components/icons";
import type { AssistantTurn, Turn, UserTurn } from "@/hooks/useChat";
import { formatPages } from "@/lib/citations";
import type { SourceResponse } from "@/lib/api";

export interface ActiveSource {
  turnKey: string;
  number: number;
}

// Below this distance from the bottom, new tokens keep the view scrolled down.
const STICK_THRESHOLD_PX = 80;

export function MessageList({
  turns,
  activeSource,
  onOpenSource,
}: {
  turns: Turn[];
  activeSource: ActiveSource | null;
  onOpenSource: (turn: AssistantTurn, number: number) => void;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);

  useEffect(() => {
    const element = scrollRef.current;
    if (element && stickRef.current) element.scrollTop = element.scrollHeight;
  }, [turns]);

  return (
    <div
      ref={scrollRef}
      onScroll={(e) => {
        const el = e.currentTarget;
        stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < STICK_THRESHOLD_PX;
      }}
      className="flex-1 overflow-y-auto"
    >
      <ol className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-6 sm:px-6" aria-live="polite">
        {turns.map((turn) =>
          turn.role === "user" ? (
            <UserMessage key={turn.key} turn={turn} />
          ) : (
            <AssistantMessage
              key={turn.key}
              turn={turn}
              activeNumber={activeSource?.turnKey === turn.key ? activeSource.number : null}
              onOpenSource={(number) => onOpenSource(turn, number)}
            />
          ),
        )}
      </ol>
    </div>
  );
}

function UserMessage({ turn }: { turn: UserTurn }) {
  const rewritten =
    turn.searchQuery !== null && turn.searchQuery.trim() !== turn.content.trim();
  return (
    <li className="flex flex-col items-end gap-1">
      <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-indigo-600 px-4 py-2.5 text-[15px] text-white">
        {turn.content}
      </p>
      {rewritten && (
        <p className="max-w-[85%] text-right text-xs text-slate-500 dark:text-slate-400">
          Recherché : « {turn.searchQuery} »
        </p>
      )}
    </li>
  );
}

function AssistantMessage({
  turn,
  activeNumber,
  onOpenSource,
}: {
  turn: AssistantTurn;
  activeNumber: number | null;
  onOpenSource: (number: number) => void;
}) {
  const streaming = turn.status === "streaming";
  return (
    <li className="flex gap-3">
      <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-500 text-white">
        <SparkIcon className="h-4 w-4" />
      </span>
      <div className="min-w-0 flex-1 pt-0.5">
        {turn.status === "searching" ? (
          <p className="flex items-center gap-2 text-sm text-slate-500 dark:text-slate-400">
            <TypingDots /> Recherche dans vos documents…
          </p>
        ) : (
          turn.content && (
            <div
              className={`whitespace-pre-wrap break-words text-[15px] leading-relaxed ${streaming ? "streaming-caret" : ""}`}
            >
              <AnswerText
                text={turn.content}
                sources={turn.sources}
                activeNumber={activeNumber}
                onCite={onOpenSource}
              />
            </div>
          )
        )}

        {turn.error && (
          <p
            role="alert"
            className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
          >
            <AlertIcon className="mt-0.5 h-4 w-4 shrink-0" />
            {turn.error}
          </p>
        )}

        {turn.sources && turn.sources.length > 0 && (
          <SourceList
            sources={turn.sources}
            activeNumber={activeNumber}
            onOpen={onOpenSource}
          />
        )}
      </div>
    </li>
  );
}

function SourceList({
  sources,
  activeNumber,
  onOpen,
}: {
  sources: SourceResponse[];
  activeNumber: number | null;
  onOpen: (number: number) => void;
}) {
  const cited = sources.filter((s) => s.cited);
  const others = sources.filter((s) => !s.cited);
  // With no citation in the answer ("je ne sais pas"), the consulted extracts stay folded.
  const [showOthers, setShowOthers] = useState(false);

  return (
    <div className="mt-3 flex flex-col gap-2">
      {cited.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {cited.map((source) => (
            <SourceChip
              key={source.number}
              source={source}
              active={source.number === activeNumber}
              onClick={() => onOpen(source.number)}
            />
          ))}
        </div>
      )}
      {others.length > 0 && (
        <div>
          <button
            type="button"
            onClick={() => setShowOthers((v) => !v)}
            aria-expanded={showOthers}
            className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
          >
            <ChevronRightIcon
              className={`h-3.5 w-3.5 transition-transform ${showOthers ? "rotate-90" : ""}`}
            />
            {cited.length > 0 ? "Autres extraits consultés" : "Extraits consultés"} ({others.length})
          </button>
          {showOthers && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {others.map((source) => (
                <SourceChip
                  key={source.number}
                  source={source}
                  active={source.number === activeNumber}
                  muted
                  onClick={() => onOpen(source.number)}
                />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function SourceChip({
  source,
  active,
  muted = false,
  onClick,
}: {
  source: SourceResponse;
  active: boolean;
  muted?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex max-w-full items-center gap-1.5 rounded-lg border px-2 py-1 text-xs transition ${
        active
          ? "border-indigo-500 bg-indigo-50 text-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-200"
          : "border-slate-200 bg-white text-slate-700 hover:border-indigo-400 hover:bg-indigo-50/50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-indigo-500"
      } ${muted && !active ? "opacity-75" : ""}`}
    >
      <span className="font-semibold text-indigo-600 tabular-nums dark:text-indigo-400">
        [{source.number}]
      </span>
      <span className="truncate">{source.filename}</span>
      <span className="shrink-0 text-slate-500 dark:text-slate-400">
        {formatPages(source.page_start, source.page_end)}
      </span>
    </button>
  );
}

function TypingDots() {
  return (
    <span className="flex gap-1" aria-hidden>
      {[0, 150, 300].map((delay) => (
        <span
          key={delay}
          className="h-1.5 w-1.5 animate-bounce rounded-full bg-indigo-400"
          style={{ animationDelay: `${delay}ms` }}
        />
      ))}
    </span>
  );
}
