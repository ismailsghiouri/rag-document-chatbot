"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  deleteConversation,
  listConversations,
  type ConversationResponse,
} from "@/lib/api";

export interface ConversationsState {
  conversations: ConversationResponse[];
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  remove: (id: string) => Promise<boolean>;
}

export function useConversations(): ConversationsState {
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setConversations(await listConversations());
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Erreur inattendue.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const remove = useCallback(
    async (id: string) => {
      try {
        await deleteConversation(id);
        setConversations((current) => current.filter((c) => c.id !== id));
        return true;
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Erreur inattendue.");
        void refresh();
        return false;
      }
    },
    [refresh],
  );

  return { conversations, loading, error, refresh, remove };
}
