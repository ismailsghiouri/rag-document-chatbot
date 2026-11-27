"use client";

import { useRef, useState } from "react";
import { ConfirmDelete } from "@/components/ConfirmDelete";
import { AlertIcon, CloseIcon, FileIcon, Spinner, UploadIcon } from "@/components/icons";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { DocumentResponse } from "@/lib/api";

export function DocumentPanel({ state }: { state: DocumentsState }) {
  const { documents, loading, uploading, error, clearError, upload, remove } = state;

  return (
    <div className="flex flex-col gap-3">
      <Dropzone uploading={uploading} onFiles={upload} />

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-2.5 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
        >
          <AlertIcon className="mt-0.5 h-4 w-4 shrink-0" />
          <p className="flex-1">{error}</p>
          <button type="button" onClick={clearError} aria-label="Fermer le message">
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>
      )}

      {loading ? (
        <p className="flex items-center gap-2 px-1 text-sm text-slate-500">
          <Spinner /> Chargement des documents…
        </p>
      ) : documents.length === 0 ? (
        <p className="px-1 text-sm text-slate-500 dark:text-slate-400">
          Aucun document pour l&apos;instant.
        </p>
      ) : (
        <ul className="flex flex-col gap-1">
          {documents.map((document) => (
            <DocumentItem
              key={document.id}
              document={document}
              onDelete={() => remove(document.id)}
            />
          ))}
        </ul>
      )}
    </div>
  );
}

function Dropzone({
  uploading,
  onFiles,
}: {
  uploading: boolean;
  onFiles: (files: readonly File[]) => Promise<void>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  return (
    // The drop itself bubbles up to ChatApp, which accepts files anywhere on the page.
    <div
      onDragOver={() => setOver(true)}
      onDragLeave={() => setOver(false)}
      onDrop={() => setOver(false)}
    >
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={uploading}
        className={`flex w-full flex-col items-center gap-1.5 rounded-xl border-2 border-dashed px-4 py-5 text-center text-sm transition ${
          over
            ? "border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/40 dark:text-indigo-300"
            : "border-slate-300 text-slate-600 hover:border-indigo-400 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-400 dark:hover:border-indigo-500 dark:hover:bg-slate-800/50"
        } disabled:cursor-wait disabled:opacity-70`}
      >
        {uploading ? (
          <Spinner className="h-6 w-6 text-indigo-500" />
        ) : (
          <UploadIcon className="h-6 w-6 text-indigo-500" />
        )}
        <span className="font-medium text-slate-800 dark:text-slate-200">
          {uploading ? "Envoi en cours…" : "Déposez vos PDF ici"}
        </span>
        {!uploading && <span className="text-xs">ou cliquez pour parcourir</span>}
      </button>
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf,.pdf"
        multiple
        hidden
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          if (files.length > 0) void onFiles(files);
        }}
      />
    </div>
  );
}

function DocumentItem({
  document,
  onDelete,
}: {
  document: DocumentResponse;
  onDelete: () => Promise<void>;
}) {
  return (
    <li className="group flex items-start gap-2.5 rounded-lg px-2 py-2 hover:bg-slate-100 dark:hover:bg-slate-800/60">
      <FileIcon className="mt-0.5 h-5 w-5 shrink-0 text-slate-400" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-medium" title={document.filename}>
          {document.filename}
        </p>
        <StatusLine document={document} />
      </div>
      <ConfirmDelete
        label={`Supprimer « ${document.filename} »`}
        onConfirm={onDelete}
        className="md:opacity-0 md:group-hover:opacity-100"
      />
    </li>
  );
}

function StatusLine({ document }: { document: DocumentResponse }) {
  const pages = `${document.pages} page${document.pages > 1 ? "s" : ""}`;
  switch (document.status) {
    case "processing":
      return (
        <p className="mt-0.5 flex items-center gap-1.5 text-xs text-amber-600 dark:text-amber-400">
          <Spinner className="h-3 w-3" /> Indexation… · {pages}
        </p>
      );
    case "ready":
      return (
        <p className="mt-0.5 flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden />
          Prêt · {pages} · {document.chunk_count} extrait{document.chunk_count > 1 ? "s" : ""}
        </p>
      );
    case "error":
      return (
        <p className="mt-0.5 text-xs text-red-600 dark:text-red-400">
          <span className="font-medium">Erreur</span>
          {document.error_message ? ` — ${document.error_message}` : ""}
        </p>
      );
  }
}
