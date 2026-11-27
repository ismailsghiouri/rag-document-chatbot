"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  deleteDocument,
  listDocuments,
  uploadDocuments,
  type DocumentResponse,
} from "@/lib/api";

const POLL_INTERVAL_MS = 2000;

function messageOf(error: unknown): string {
  return error instanceof ApiError ? error.message : "Erreur inattendue.";
}

export interface DocumentsState {
  documents: DocumentResponse[];
  loading: boolean;
  uploading: boolean;
  error: string | null;
  clearError: () => void;
  upload: (files: readonly File[]) => Promise<void>;
  remove: (id: string) => Promise<void>;
}

export function useDocuments(): DocumentsState {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Indexing runs in the background on the server: poll until no document is processing.
  const processing = documents.some((d) => d.status === "processing");
  useEffect(() => {
    if (!processing) return;
    const timer = window.setInterval(() => void refresh(), POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [processing, refresh]);

  const upload = useCallback(async (files: readonly File[]) => {
    const pdfs = files.filter(
      (f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"),
    );
    const rejected = files.filter((f) => !pdfs.includes(f)).map((f) => `« ${f.name} »`);
    setError(
      rejected.length > 0
        ? `${rejected.join(", ")} ${rejected.length > 1 ? "ne sont pas des fichiers PDF" : "n'est pas un fichier PDF"} : ignoré.`
        : null,
    );
    if (pdfs.length === 0) return;

    setUploading(true);
    try {
      const created = await uploadDocuments(pdfs);
      setDocuments((current) => [...created, ...current]);
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setUploading(false);
    }
  }, []);

  const remove = useCallback(
    async (id: string) => {
      try {
        await deleteDocument(id);
        setDocuments((current) => current.filter((d) => d.id !== id));
      } catch (err) {
        setError(messageOf(err));
        void refresh();
      }
    },
    [refresh],
  );

  const clearError = useCallback(() => setError(null), []);

  return { documents, loading, uploading, error, clearError, upload, remove };
}
