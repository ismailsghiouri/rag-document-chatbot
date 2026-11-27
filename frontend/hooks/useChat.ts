"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  createConversation,
  getConversation,
  isAbortError,
  streamChat,
  type MessageResponse,
  type SourceResponse,
} from "@/lib/api";

export interface UserTurn {
  key: string;
  role: "user";
  content: string;
  /** The standalone question actually searched (rewritten from the history). */
  searchQuery: string | null;
}

export interface AssistantTurn {
  key: string;
  role: "assistant";
  content: string;
  sources: SourceResponse[] | null;
  status: "searching" | "streaming" | "done" | "error";
  error: string | null;
}

export type Turn = UserTurn | AssistantTurn;

const INTERRUPTED_MESSAGE = "La réponse a été interrompue.";
const STOPPED_MESSAGE = "Génération arrêtée : cette réponse n'a pas été enregistrée.";

let keyCounter = 0;
function newKey(): string {
  keyCounter += 1;
  return `local-${keyCounter}`;
}

function fromMessage(message: MessageResponse): Turn {
  const key = `message-${message.id}`;
  if (message.role === "user") {
    return { key, role: "user", content: message.content, searchQuery: message.search_query };
  }
  return {
    key,
    role: "assistant",
    content: message.content,
    sources: message.sources,
    status: "done",
    error: null,
  };
}

export interface ChatState {
  conversationId: string | null;
  turns: Turn[];
  loading: boolean;
  loadError: string | null;
  streaming: boolean;
  open: (id: string | null) => Promise<void>;
  send: (question: string) => Promise<void>;
  stop: () => void;
}

/**
 * The open conversation and its streamed answers.
 *
 * `onSaved` runs after each question (the conversation list shows the new title and order).
 */
export function useChat({ onSaved }: { onSaved: () => void }): ChatState {
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);

  const conversationRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  // Ignores the response of a conversation opened before the latest one.
  const openRequestRef = useRef(0);
  const onSavedRef = useRef(onSaved);
  onSavedRef.current = onSaved;

  useEffect(() => () => abortRef.current?.abort(), []);

  const selectConversation = useCallback((id: string | null) => {
    conversationRef.current = id;
    setConversationId(id);
  }, []);

  const open = useCallback(
    async (id: string | null) => {
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
        setStreaming(false);
      }
      const request = ++openRequestRef.current;
      selectConversation(id);
      setTurns([]);
      setLoadError(null);
      if (id === null) {
        setLoading(false);
        return;
      }
      setLoading(true);
      try {
        const conversation = await getConversation(id);
        if (request === openRequestRef.current) setTurns(conversation.messages.map(fromMessage));
      } catch (error) {
        if (request === openRequestRef.current) {
          setLoadError(error instanceof ApiError ? error.message : "Erreur inattendue.");
        }
      } finally {
        if (request === openRequestRef.current) setLoading(false);
      }
    },
    [selectConversation],
  );

  const send = useCallback(
    async (question: string) => {
      if (abortRef.current) return;
      const userKey = newKey();
      const assistantKey = newKey();
      const updateAssistant = (update: (turn: AssistantTurn) => AssistantTurn) =>
        setTurns((current) =>
          current.map((t) => (t.key === assistantKey && t.role === "assistant" ? update(t) : t)),
        );

      setTurns((current) => [
        ...current,
        { key: userKey, role: "user", content: question, searchQuery: null },
        {
          key: assistantKey,
          role: "assistant",
          content: "",
          sources: null,
          status: "searching",
          error: null,
        },
      ]);
      const controller = new AbortController();
      abortRef.current = controller;
      setStreaming(true);

      let finished = false;
      try {
        let id = conversationRef.current;
        if (id === null) {
          id = (await createConversation()).id;
          // Opened elsewhere meanwhile: drop this question.
          if (controller.signal.aborted) return;
          selectConversation(id);
        }
        await streamChat(
          { question, conversation_id: id },
          {
            signal: controller.signal,
            onEvent: (event) => {
              switch (event.type) {
                case "search":
                  setTurns((current) =>
                    current.map((t) =>
                      t.key === userKey && t.role === "user" ? { ...t, searchQuery: event.query } : t,
                    ),
                  );
                  break;
                case "token":
                  updateAssistant((t) => ({
                    ...t,
                    status: "streaming",
                    content: t.content + event.text,
                  }));
                  break;
                case "sources":
                  updateAssistant((t) => ({ ...t, sources: event.sources }));
                  break;
                case "done":
                  finished = true;
                  updateAssistant((t) => ({ ...t, status: "done" }));
                  break;
                case "error":
                  finished = true;
                  updateAssistant((t) => ({ ...t, status: "error", error: event.message }));
                  break;
              }
            },
          },
        );
        if (!finished) {
          updateAssistant((t) => ({ ...t, status: "error", error: INTERRUPTED_MESSAGE }));
        }
      } catch (error) {
        const message = isAbortError(error)
          ? STOPPED_MESSAGE
          : error instanceof ApiError
            ? error.message
            : "Erreur inattendue.";
        updateAssistant((t) => ({ ...t, status: "error", error: message }));
      } finally {
        // Not when a newer question took over (another conversation was opened meanwhile).
        if (abortRef.current === controller) {
          abortRef.current = null;
          setStreaming(false);
        }
        onSavedRef.current();
      }
    },
    [selectConversation],
  );

  const stop = useCallback(() => abortRef.current?.abort(), []);

  return { conversationId, turns, loading, loadError, streaming, open, send, stop };
}
