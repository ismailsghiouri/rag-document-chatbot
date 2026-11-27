"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { SendIcon, StopIcon } from "@/components/icons";

// Mirrors `MAX_QUESTION_LENGTH` in app/api/chat.py.
const MAX_QUESTION_LENGTH = 1000;
const MAX_HEIGHT_PX = 200;

export function Composer({
  streaming,
  disabledReason,
  onSend,
  onStop,
}: {
  streaming: boolean;
  /** Why no question can be asked (no document ready...), shown in place of the placeholder. */
  disabledReason: string | null;
  onSend: (question: string) => void;
  onStop: () => void;
}) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Grow with the content, up to a few lines.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT_PX)}px`;
  }, [value]);

  const question = value.trim();
  const canSend = !streaming && disabledReason === null && question.length > 0;

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (!canSend) return;
    onSend(question);
    setValue("");
  };

  return (
    <form
      onSubmit={submit}
      className="mx-auto w-full max-w-3xl px-3 pb-3 sm:px-6 sm:pb-5"
    >
      <div className="flex items-end gap-2 rounded-2xl border border-slate-300 bg-white p-2 shadow-sm transition focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-900">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
          rows={1}
          maxLength={MAX_QUESTION_LENGTH}
          disabled={disabledReason !== null}
          placeholder={disabledReason ?? "Posez une question sur vos documents…"}
          aria-label="Votre question"
          className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-1.5 text-[15px] outline-none placeholder:text-slate-400 disabled:cursor-not-allowed dark:placeholder:text-slate-500"
        />
        {streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-white transition hover:bg-slate-700 dark:bg-slate-200 dark:text-slate-900 dark:hover:bg-white"
            aria-label="Arrêter la génération"
            title="Arrêter"
          >
            <StopIcon className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!canSend}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white transition hover:bg-indigo-700 disabled:bg-slate-200 disabled:text-slate-400 dark:disabled:bg-slate-800 dark:disabled:text-slate-600"
            aria-label="Envoyer"
            title="Envoyer (Entrée)"
          >
            <SendIcon className="h-4 w-4" />
          </button>
        )}
      </div>
      <p className="mt-1.5 hidden px-2 text-center text-xs text-slate-400 sm:block dark:text-slate-500">
        Les réponses s&apos;appuient uniquement sur vos documents. Entrée pour envoyer, Maj+Entrée
        pour un saut de ligne
        {value.length > MAX_QUESTION_LENGTH * 0.8 && ` · ${value.length}/${MAX_QUESTION_LENGTH}`}
      </p>
    </form>
  );
}
