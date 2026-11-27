"use client";

import { ConfirmDelete } from "@/components/ConfirmDelete";
import { ChatIcon, Spinner } from "@/components/icons";
import type { ConversationsState } from "@/hooks/useConversations";

export const UNTITLED_CONVERSATION = "Nouvelle conversation";

const dayFormat = new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short" });
const timeFormat = new Intl.DateTimeFormat("fr-FR", { hour: "2-digit", minute: "2-digit" });

function formatDate(iso: string): string {
  const date = new Date(iso);
  const today = new Date();
  return date.toDateString() === today.toDateString()
    ? timeFormat.format(date)
    : dayFormat.format(date);
}

export function ConversationList({
  state,
  activeId,
  onOpen,
  onDeleted,
}: {
  state: ConversationsState;
  activeId: string | null;
  onOpen: (id: string) => void;
  onDeleted: (id: string) => void;
}) {
  const { conversations, loading, error, remove } = state;

  if (loading) {
    return (
      <p className="flex items-center gap-2 px-1 text-sm text-slate-500">
        <Spinner /> Chargement…
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {error && (
        <p role="alert" className="px-1 text-sm text-red-600 dark:text-red-400">
          {error}
        </p>
      )}
      {conversations.length === 0 ? (
        <p className="px-1 text-sm text-slate-500 dark:text-slate-400">
          Vos conversations apparaîtront ici.
        </p>
      ) : (
        <ul className="flex flex-col gap-0.5">
          {conversations.map((conversation) => {
            const active = conversation.id === activeId;
            const title = conversation.title ?? UNTITLED_CONVERSATION;
            return (
              <li
                key={conversation.id}
                className={`group flex items-center gap-1 rounded-lg pr-1 transition ${
                  active
                    ? "bg-indigo-50 text-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-100"
                    : "hover:bg-slate-100 dark:hover:bg-slate-800/60"
                }`}
              >
                <button
                  type="button"
                  onClick={() => onOpen(conversation.id)}
                  aria-current={active ? "page" : undefined}
                  className="flex min-w-0 flex-1 items-center gap-2.5 px-2 py-2 text-left"
                >
                  <ChatIcon
                    className={`h-4 w-4 shrink-0 ${active ? "text-indigo-500" : "text-slate-400"}`}
                  />
                  <span className="min-w-0 flex-1">
                    <span
                      className={`block truncate text-sm ${conversation.title ? "" : "italic text-slate-500"}`}
                      title={title}
                    >
                      {title}
                    </span>
                    <span className="block text-xs text-slate-500 dark:text-slate-400">
                      {formatDate(conversation.updated_at)}
                    </span>
                  </span>
                </button>
                <ConfirmDelete
                  label={`Supprimer la conversation « ${title} »`}
                  onConfirm={async () => {
                    if (await remove(conversation.id)) onDeleted(conversation.id);
                  }}
                  className="md:opacity-0 md:group-hover:opacity-100"
                />
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
