import type {
  ChatMessage,
  ChatSession,
  DocumentItem,
  MetricsSummary,
  StreamCallbacks,
  Workspace,
  WorkspaceDetail,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as {
        error?: { message?: string };
        detail?: string;
      };
      detail = errBody.error?.message ?? errBody.detail ?? detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const api = {
  listWorkspaces(): Promise<Workspace[]> {
    return request<Workspace[]>("/api/v1/workspaces");
  },

  createWorkspace(name: string, slug?: string): Promise<Workspace> {
    return request<Workspace>("/api/v1/workspaces", {
      method: "POST",
      body: JSON.stringify({ name, slug: slug || undefined }),
    });
  },

  getWorkspaceDetail(workspaceId: string): Promise<WorkspaceDetail> {
    return request<WorkspaceDetail>(`/api/v1/workspaces/${workspaceId}`);
  },

  deleteWorkspace(workspaceId: string): Promise<void> {
    return request<void>(`/api/v1/workspaces/${workspaceId}`, { method: "DELETE" });
  },

  listDocuments(workspaceId: string): Promise<{ items: DocumentItem[]; total: number }> {
    return request<{ items: DocumentItem[]; total: number }>(
      `/api/v1/workspaces/${workspaceId}/documents?limit=200`
    );
  },

  uploadDocument(workspaceId: string, file: File): Promise<{ document: DocumentItem }> {
    const formData = new FormData();
    formData.append("file", file);
    return request<{ document: DocumentItem }>(
      `/api/v1/workspaces/${workspaceId}/documents`,
      {
        method: "POST",
        body: formData,
      }
    );
  },

  deleteDocument(workspaceId: string, documentId: string): Promise<void> {
    return request<void>(`/api/v1/workspaces/${workspaceId}/documents/${documentId}`, {
      method: "DELETE",
    });
  },

  listSessions(workspaceId: string): Promise<ChatSession[]> {
    return request<ChatSession[]>(`/api/v1/workspaces/${workspaceId}/sessions`);
  },

  createSession(workspaceId: string, title = "New Chat"): Promise<ChatSession> {
    return request<ChatSession>(`/api/v1/workspaces/${workspaceId}/sessions`, {
      method: "POST",
      body: JSON.stringify({ title }),
    });
  },

  deleteSession(workspaceId: string, sessionId: string): Promise<void> {
    return request<void>(`/api/v1/workspaces/${workspaceId}/sessions/${sessionId}`, {
      method: "DELETE",
    });
  },

  listMessages(workspaceId: string, sessionId: string): Promise<ChatMessage[]> {
    return request<ChatMessage[]>(
      `/api/v1/workspaces/${workspaceId}/sessions/${sessionId}/messages`
    );
  },

  getMetricsSummary(workspaceId: string): Promise<MetricsSummary> {
    return request<MetricsSummary>(`/api/v1/workspaces/${workspaceId}/metrics/summary`);
  },

  async streamChat(
    workspaceId: string,
    sessionId: string,
    payload: { query: string; document_ids?: string[]; top_k?: number },
    callbacks: StreamCallbacks,
    signal?: AbortSignal
  ): Promise<void> {
    const res = await fetch(
      `${API_BASE}/api/v1/workspaces/${workspaceId}/sessions/${sessionId}/chat`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, stream: true }),
        signal,
      }
    );

    if (!res.ok || !res.body) {
      let detail = `Chat request failed (${res.status})`;
      try {
        const body = (await res.json()) as { error?: { message?: string } };
        if (body.error?.message) detail = body.error.message;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const dispatchBlock = (block: string) => {
      if (!block.trim()) return;
      let eventName = "";
      let dataRaw = "";
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataRaw += line.slice(5).trim();
        }
      }
      if (!eventName || !dataRaw) return;
      const parsed = JSON.parse(dataRaw);
      if (eventName === "citations") {
        callbacks.onCitations?.(parsed);
      } else if (eventName === "token") {
        callbacks.onToken?.(parsed.delta ?? "");
      } else if (eventName === "metrics") {
        callbacks.onMetrics?.(parsed);
      } else if (eventName === "done") {
        callbacks.onDone?.();
      } else if (eventName === "error") {
        callbacks.onError?.(parsed.message ?? "Streaming failed");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        dispatchBlock(part);
      }
    }

    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  },
};
