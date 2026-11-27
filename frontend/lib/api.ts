// Typed client for the FastAPI backend. Types mirror the Pydantic schemas.

import { SseParser, type SseMessage } from "@/lib/sse";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8001";

/** Mirrors `app.api.health.HealthResponse`. */
export interface HealthResponse {
  status: "ok" | "degraded";
  database: "ok" | "unavailable";
}

/** Mirrors `app.db.models.DocumentStatus`. */
export type DocumentStatus = "processing" | "ready" | "error";

/** Mirrors `app.api.documents.DocumentResponse`. */
export interface DocumentResponse {
  id: string;
  filename: string;
  pages: number;
  status: DocumentStatus;
  /** Set when status is "error"; meant to be displayed as is. */
  error_message: string | null;
  /** 0 until the document is ready. */
  chunk_count: number;
  uploaded_at: string;
}

/** Mirrors `app.api.chat.SourceResponse`. */
export interface SourceResponse {
  /** The number cited in the answer, e.g. 2 for "[2]". */
  number: number;
  chunk_id: number;
  document_id: string;
  filename: string;
  page_start: number;
  page_end: number;
  excerpt: string;
  cited: boolean;
}

/** Mirrors `app.api.conversations.ConversationResponse`. */
export interface ConversationResponse {
  id: string;
  /** Null until the first question is answered. */
  title: string | null;
  created_at: string;
  updated_at: string;
}

/** Mirrors `app.db.models.MessageRole`. */
export type MessageRole = "user" | "assistant";

/** Mirrors `app.api.conversations.MessageResponse`. */
export interface MessageResponse {
  id: number;
  role: MessageRole;
  content: string;
  /** User messages: the standalone question searched. */
  search_query: string | null;
  /** Assistant messages: the sources, as in the `sources` event of /chat. */
  sources: SourceResponse[] | null;
  created_at: string;
}

/** Mirrors `app.api.conversations.ConversationDetailResponse`. */
export interface ConversationDetailResponse extends ConversationResponse {
  /** Oldest first. */
  messages: MessageResponse[];
}

/** Mirrors `app.api.chat.ChatRequest`. */
export interface ChatRequest {
  question: string;
  conversation_id?: string | null;
  document_ids?: string[] | null;
}

/** The server-sent events of `POST /chat`. */
export type ChatEvent =
  | { type: "search"; query: string }
  | { type: "token"; text: string }
  | { type: "sources"; sources: SourceResponse[] }
  | { type: "done" }
  | { type: "error"; message: string };

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(`${API_URL}${path}`, init);
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError("Impossible de joindre le serveur.", null);
  }
}

/** The error to show for a failed response: the backend's `detail` when it is a message. */
async function errorFrom(response: Response): Promise<ApiError> {
  let message = `Erreur du serveur (${response.status}).`;
  try {
    const body: unknown = await response.json();
    if (isRecord(body) && typeof body.detail === "string") message = body.detail;
  } catch {
    // Not JSON: keep the generic message.
  }
  return new ApiError(message, response.status);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await send(path, { cache: "no-store", ...init });
  if (!response.ok) throw await errorFrom(response);
  return (await response.json()) as T;
}

async function requestNoContent(path: string, init?: RequestInit): Promise<void> {
  const response = await send(path, init);
  if (!response.ok) throw await errorFrom(response);
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await send("/health", { cache: "no-store" });
  // /health answers 503 with a valid body when the database is down.
  if (!response.ok && response.status !== 503) throw await errorFrom(response);
  return (await response.json()) as HealthResponse;
}

// --- Documents ---

export function listDocuments(): Promise<DocumentResponse[]> {
  return request<DocumentResponse[]>("/documents");
}

export function getDocument(id: string): Promise<DocumentResponse> {
  return request<DocumentResponse>(`/documents/${id}`);
}

/** Register the PDFs; they are returned as `processing` and indexed in the background. */
export function uploadDocuments(files: readonly File[]): Promise<DocumentResponse[]> {
  const body = new FormData();
  for (const file of files) body.append("files", file, file.name);
  return request<DocumentResponse[]>("/documents", { method: "POST", body });
}

export function deleteDocument(id: string): Promise<void> {
  return requestNoContent(`/documents/${id}`, { method: "DELETE" });
}

// --- Conversations ---

export function listConversations(): Promise<ConversationResponse[]> {
  return request<ConversationResponse[]>("/conversations");
}

export function getConversation(id: string): Promise<ConversationDetailResponse> {
  return request<ConversationDetailResponse>(`/conversations/${id}`);
}

export function createConversation(): Promise<ConversationResponse> {
  return request<ConversationResponse>("/conversations", { method: "POST" });
}

export function deleteConversation(id: string): Promise<void> {
  return requestNoContent(`/conversations/${id}`, { method: "DELETE" });
}

// --- Chat ---

function toChatEvent({ event, data }: SseMessage): ChatEvent | null {
  let payload: unknown;
  try {
    payload = JSON.parse(data);
  } catch {
    return null;
  }
  if (!isRecord(payload)) return null;
  switch (event) {
    case "search":
      return typeof payload.query === "string" ? { type: "search", query: payload.query } : null;
    case "token":
      return typeof payload.text === "string" ? { type: "token", text: payload.text } : null;
    case "sources":
      return Array.isArray(payload.sources)
        ? { type: "sources", sources: payload.sources as SourceResponse[] }
        : null;
    case "done":
      return { type: "done" };
    case "error":
      return typeof payload.message === "string"
        ? { type: "error", message: payload.message }
        : null;
    default:
      return null;
  }
}

/**
 * Ask a question and call `onEvent` for each server-sent event, until the stream ends.
 *
 * Refusals (no document ready, unknown conversation, LLM unavailable...) reject with an
 * `ApiError` carrying the backend's message; aborting through `signal` rejects with an
 * `AbortError`.
 */
export async function streamChat(
  body: ChatRequest,
  { signal, onEvent }: { signal?: AbortSignal; onEvent: (event: ChatEvent) => void },
): Promise<void> {
  const response = await send("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw await errorFrom(response);
  if (!response.body) throw new ApiError("Réponse du serveur illisible.", response.status);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      const text = done ? decoder.decode() : decoder.decode(value, { stream: true });
      for (const message of parser.push(text)) {
        const event = toChatEvent(message);
        if (event) onEvent(event);
      }
      if (done) return;
    }
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError("La connexion au serveur a été interrompue.", null);
  }
}
