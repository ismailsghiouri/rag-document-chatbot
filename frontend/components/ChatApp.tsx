"use client";

import { useCallback, useRef, useState, type DragEvent } from "react";
import { Composer } from "@/components/Composer";
import { UNTITLED_CONVERSATION } from "@/components/ConversationList";
import { AlertIcon, FileIcon, MenuIcon, Spinner, UploadIcon } from "@/components/icons";
import { MessageList, type ActiveSource } from "@/components/MessageList";
import { Sidebar, type SidebarTab } from "@/components/Sidebar";
import { SourcePanel } from "@/components/SourcePanel";
import { useChat, type AssistantTurn } from "@/hooks/useChat";
import { useConversations } from "@/hooks/useConversations";
import { useDocuments } from "@/hooks/useDocuments";

const SUGGESTIONS = [
  "Résume le document en quelques points.",
  "Quelles sont les dates importantes mentionnées ?",
  "Quelles sont les conclusions principales ?",
];

function hasFiles(e: DragEvent): boolean {
  return Array.from(e.dataTransfer.types).includes("Files");
}

export function ChatApp() {
  const documents = useDocuments();
  const conversations = useConversations();
  const { refresh: refreshConversations } = conversations;
  const chat = useChat({ onSaved: () => void refreshConversations() });

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [tab, setTab] = useState<SidebarTab>("conversations");
  const [activeSource, setActiveSource] = useState<ActiveSource | null>(null);
  const [dragging, setDragging] = useState(false);
  // dragenter/dragleave fire for every child crossed: count them to know when the drag leaves.
  const dragDepth = useRef(0);

  const { open } = chat;
  const openConversation = useCallback(
    (id: string | null) => {
      setActiveSource(null);
      setSidebarOpen(false);
      void open(id);
    },
    [open],
  );

  const ready = documents.documents.some((d) => d.status === "ready");
  const indexing = documents.documents.some((d) => d.status === "processing");
  const disabledReason = documents.loading
    ? "Chargement…"
    : ready
      ? null
      : indexing
        ? "Indexation de vos documents en cours…"
        : "Importez un PDF pour commencer";

  const activeTurn = activeSource
    ? chat.turns.find(
        (t): t is AssistantTurn => t.key === activeSource.turnKey && t.role === "assistant",
      )
    : undefined;
  const closeSource = useCallback(() => setActiveSource(null), []);

  const title = chat.conversationId
    ? (conversations.conversations.find((c) => c.id === chat.conversationId)?.title ??
      UNTITLED_CONVERSATION)
    : UNTITLED_CONVERSATION;

  const showDocuments = () => {
    setTab("documents");
    setSidebarOpen(true);
  };

  return (
    <div
      className="relative flex h-dvh overflow-hidden"
      onDragEnter={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragDepth.current += 1;
        setDragging(true);
      }}
      onDragOver={(e) => {
        if (hasFiles(e)) e.preventDefault();
      }}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (dragDepth.current === 0) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        dragDepth.current = 0;
        setDragging(false);
        const files = Array.from(e.dataTransfer.files);
        if (files.length === 0 || documents.uploading) return;
        setTab("documents");
        void documents.upload(files);
      }}
    >
      {/* Sidebar: static from md, a drawer below. */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/40 md:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[85vw] max-w-80 border-r border-slate-200 transition-transform duration-200 md:static md:w-72 md:translate-x-0 lg:w-80 dark:border-slate-800 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
        aria-label="Conversations et documents"
      >
        <Sidebar
          tab={tab}
          onTabChange={setTab}
          conversations={conversations}
          documents={documents}
          activeConversationId={chat.conversationId}
          onNewConversation={() => openConversation(null)}
          onOpenConversation={openConversation}
          onConversationDeleted={(id) => {
            if (id === chat.conversationId) openConversation(null);
          }}
          onClose={() => setSidebarOpen(false)}
        />
      </aside>

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b border-slate-200 px-3 sm:px-4 dark:border-slate-800">
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 md:hidden dark:text-slate-300 dark:hover:bg-slate-800"
            aria-label="Ouvrir le menu"
          >
            <MenuIcon className="h-5 w-5" />
          </button>
          <h2 className="min-w-0 flex-1 truncate font-medium">{title}</h2>
          {indexing && (
            <button
              type="button"
              onClick={showDocuments}
              className="flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-xs text-amber-700 dark:bg-amber-950/40 dark:text-amber-300"
            >
              <Spinner className="h-3 w-3" /> Indexation…
            </button>
          )}
        </header>

        {chat.loading ? (
          <div className="flex flex-1 items-center justify-center text-slate-500">
            <Spinner className="h-6 w-6" />
          </div>
        ) : chat.loadError ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center">
            <AlertIcon className="h-8 w-8 text-red-500" />
            <p className="text-slate-700 dark:text-slate-300">{chat.loadError}</p>
            <button
              type="button"
              onClick={() => openConversation(null)}
              className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              Nouvelle conversation
            </button>
          </div>
        ) : chat.turns.length === 0 ? (
          <EmptyState
            ready={ready}
            documentCount={documents.documents.length}
            onImport={showDocuments}
            onSuggestion={(q) => void chat.send(q)}
          />
        ) : (
          <MessageList
            turns={chat.turns}
            activeSource={activeTurn ? activeSource : null}
            onOpenSource={(turn, number) => setActiveSource({ turnKey: turn.key, number })}
          />
        )}

        <Composer
          streaming={chat.streaming}
          disabledReason={disabledReason}
          onSend={(q) => void chat.send(q)}
          onStop={chat.stop}
        />
      </main>

      {activeSource && activeTurn?.sources && (
        <SourcePanel
          sources={activeTurn.sources}
          number={activeSource.number}
          onSelect={(number) => setActiveSource({ turnKey: activeTurn.key, number })}
          onClose={closeSource}
        />
      )}

      {dragging && (
        <div className="pointer-events-none fixed inset-0 z-[60] flex items-center justify-center bg-indigo-600/10 p-6 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-indigo-500 bg-white/90 px-10 py-8 text-center shadow-xl dark:bg-slate-900/90">
            <UploadIcon className="h-10 w-10 text-indigo-500" />
            <p className="text-lg font-semibold">Déposez vos PDF pour les indexer</p>
            <p className="text-sm text-slate-500 dark:text-slate-400">
              Ils seront consultables dès la fin de l&apos;indexation.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

function EmptyState({
  ready,
  documentCount,
  onImport,
  onSuggestion,
}: {
  ready: boolean;
  documentCount: number;
  onImport: () => void;
  onSuggestion: (question: string) => void;
}) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center overflow-y-auto px-6 py-10 text-center">
      <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 dark:bg-indigo-950/50 dark:text-indigo-400">
        <FileIcon className="h-7 w-7" />
      </span>
      <h3 className="mt-4 text-xl font-semibold tracking-tight">
        {ready ? "Que voulez-vous savoir ?" : "Discutez avec vos PDF"}
      </h3>
      <p className="mt-2 max-w-md text-sm text-slate-600 dark:text-slate-400">
        {ready
          ? "Les réponses s'appuient uniquement sur vos documents. Cliquez sur une citation [1] pour voir l'extrait et la page d'origine."
          : "Glissez-déposez un ou plusieurs PDF n'importe où sur la page, puis posez vos questions : chaque réponse cite le document et la page."}
      </p>
      {ready ? (
        <div className="mt-6 flex w-full max-w-md flex-col gap-2">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => onSuggestion(suggestion)}
              className="rounded-xl border border-slate-200 px-4 py-2.5 text-left text-sm text-slate-700 transition hover:border-indigo-400 hover:bg-indigo-50/50 dark:border-slate-800 dark:text-slate-300 dark:hover:border-indigo-500 dark:hover:bg-indigo-950/30"
            >
              {suggestion}
            </button>
          ))}
        </div>
      ) : (
        <button
          type="button"
          onClick={onImport}
          className="mt-6 flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-indigo-700"
        >
          <UploadIcon className="h-4 w-4" />
          {documentCount > 0 ? "Voir mes documents" : "Importer des PDF"}
        </button>
      )}
    </div>
  );
}
