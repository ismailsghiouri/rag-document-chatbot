"use client";

import type { ReactNode } from "react";
import { BackendStatus } from "@/components/BackendStatus";
import { ConversationList } from "@/components/ConversationList";
import { DocumentPanel } from "@/components/DocumentPanel";
import { CloseIcon, PlusIcon, SparkIcon } from "@/components/icons";
import { ThemeToggle } from "@/components/ThemeToggle";
import type { ConversationsState } from "@/hooks/useConversations";
import type { DocumentsState } from "@/hooks/useDocuments";

export type SidebarTab = "conversations" | "documents";

export function Sidebar({
  tab,
  onTabChange,
  conversations,
  documents,
  activeConversationId,
  onNewConversation,
  onOpenConversation,
  onConversationDeleted,
  onClose,
}: {
  tab: SidebarTab;
  onTabChange: (tab: SidebarTab) => void;
  conversations: ConversationsState;
  documents: DocumentsState;
  activeConversationId: string | null;
  onNewConversation: () => void;
  onOpenConversation: (id: string) => void;
  onConversationDeleted: (id: string) => void;
  /** Closes the drawer on small screens. */
  onClose: () => void;
}) {
  const processing = documents.documents.filter((d) => d.status === "processing").length;

  return (
    <div className="flex h-full flex-col bg-slate-50 dark:bg-slate-900">
      <div className="flex items-center gap-2 px-4 pb-2 pt-4">
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-500 text-white">
          <SparkIcon className="h-4 w-4" />
        </span>
        <h1 className="flex-1 font-semibold tracking-tight">DocChat</h1>
        <ThemeToggle />
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-2 text-slate-500 hover:bg-slate-200/70 md:hidden dark:hover:bg-slate-800"
          aria-label="Fermer le menu"
        >
          <CloseIcon className="h-5 w-5" />
        </button>
      </div>

      <div className="px-3 py-2">
        <button
          type="button"
          onClick={onNewConversation}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-3 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700"
        >
          <PlusIcon className="h-4 w-4" /> Nouvelle conversation
        </button>
      </div>

      <div
        role="tablist"
        aria-label="Navigation"
        className="mx-3 mt-1 grid grid-cols-2 rounded-lg bg-slate-200/70 p-1 text-sm dark:bg-slate-800"
      >
        <TabButton active={tab === "conversations"} onClick={() => onTabChange("conversations")}>
          Conversations
        </TabButton>
        <TabButton active={tab === "documents"} onClick={() => onTabChange("documents")}>
          Documents
          <span className="ml-1.5 rounded-full bg-slate-300/70 px-1.5 text-xs tabular-nums dark:bg-slate-700">
            {documents.documents.length}
          </span>
          {processing > 0 && (
            <span
              className="ml-1 h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500"
              aria-label={`${processing} en cours d'indexation`}
            />
          )}
        </TabButton>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3" role="tabpanel">
        {tab === "conversations" ? (
          <ConversationList
            state={conversations}
            activeId={activeConversationId}
            onOpen={onOpenConversation}
            onDeleted={onConversationDeleted}
          />
        ) : (
          <DocumentPanel state={documents} />
        )}
      </div>

      <div className="border-t border-slate-200 px-4 py-3 dark:border-slate-800">
        <BackendStatus />
      </div>
    </div>
  );
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      onClick={onClick}
      className={`flex items-center justify-center rounded-md px-2 py-1.5 font-medium transition ${
        active
          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-950 dark:text-slate-100"
          : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
      }`}
    >
      {children}
    </button>
  );
}
