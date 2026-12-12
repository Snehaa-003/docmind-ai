import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { ChatPane } from "./components/ChatPane";
import { DocumentPanel } from "./components/DocumentPanel";
import { WorkspaceBar } from "./components/WorkspaceBar";
import type {
  ChatMessage,
  ChatSession,
  Citation,
  DocumentItem,
  MetricsSummary,
  Workspace,
  WorkspaceDetail,
} from "./types/api";

export function App() {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceDetail | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);

  const [uploading, setUploading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [streamingContent, setStreamingContent] = useState("");
  const [streamingCitations, setStreamingCitations] = useState<Citation[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const loadWorkspaceData = useCallback(async (workspaceId: string) => {
    const [detail, docsRes, sessList, metricsRes] = await Promise.all([
      api.getWorkspaceDetail(workspaceId),
      api.listDocuments(workspaceId),
      api.listSessions(workspaceId),
      api.getMetricsSummary(workspaceId),
    ]);
    setActiveWorkspace(detail);
    setDocuments(docsRes.items);
    setSelectedDocIds([]);
    setSessions(sessList);
    setMetrics(metricsRes);

    if (sessList.length > 0) {
      const firstId = sessList[0].id;
      setActiveSessionId(firstId);
      const msgs = await api.listMessages(workspaceId, firstId);
      setMessages(msgs);
    } else {
      const created = await api.createSession(workspaceId);
      setSessions([created]);
      setActiveSessionId(created.id);
      setMessages([]);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        let wsList = await api.listWorkspaces();
        if (wsList.length === 0) {
          const defaultWs = await api.createWorkspace("Default Workspace");
          wsList = [defaultWs];
        }
        if (cancelled) return;
        setWorkspaces(wsList);
        await loadWorkspaceData(wsList[0].id);
      } catch (err) {
        if (!cancelled) {
          setErrorBanner(err instanceof Error ? err.message : "Failed to initialize app");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [loadWorkspaceData]);

  // Poll indexing status while any document is pending or processing
  useEffect(() => {
    const wsId = activeWorkspace?.id;
    if (!wsId) return;
    const hasPending = documents.some(
      (d) => d.status === "pending" || d.status === "processing"
    );
    if (!hasPending) return;

    const timer = window.setInterval(async () => {
      try {
        const [docsRes, detail] = await Promise.all([
          api.listDocuments(wsId),
          api.getWorkspaceDetail(wsId),
        ]);
        setDocuments(docsRes.items);
        setActiveWorkspace(detail);
      } catch {
        // ignore transient poll failure
      }
    }, 1500);

    return () => window.clearInterval(timer);
  }, [activeWorkspace?.id, documents]);

  const handleSelectWorkspace = async (workspaceId: string) => {
    setErrorBanner(null);
    await loadWorkspaceData(workspaceId);
  };

  const handleCreateWorkspace = async (name: string) => {
    setErrorBanner(null);
    try {
      const created = await api.createWorkspace(name);
      setWorkspaces((prev) => [created, ...prev]);
      await loadWorkspaceData(created.id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to create workspace");
    }
  };

  const handleDeleteWorkspace = async (workspaceId: string) => {
    setErrorBanner(null);
    try {
      await api.deleteWorkspace(workspaceId);
      const remaining = workspaces.filter((w) => w.id !== workspaceId);
      setWorkspaces(remaining);
      if (remaining.length > 0) {
        await loadWorkspaceData(remaining[0].id);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to delete workspace");
    }
  };

  const handleUploadFiles = async (files: FileList | File[]) => {
    if (!activeWorkspace) return;
    setErrorBanner(null);
    setUploading(true);
    try {
      for (const file of Array.from(files)) {
        await api.uploadDocument(activeWorkspace.id, file);
      }
      const [docsRes, detail] = await Promise.all([
        api.listDocuments(activeWorkspace.id),
        api.getWorkspaceDetail(activeWorkspace.id),
      ]);
      setDocuments(docsRes.items);
      setActiveWorkspace(detail);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    if (!activeWorkspace) return;
    setErrorBanner(null);
    try {
      await api.deleteDocument(activeWorkspace.id, docId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      const [docsRes, detail] = await Promise.all([
        api.listDocuments(activeWorkspace.id),
        api.getWorkspaceDetail(activeWorkspace.id),
      ]);
      setDocuments(docsRes.items);
      setActiveWorkspace(detail);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to delete document");
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    if (!activeWorkspace) return;
    setActiveSessionId(sessionId);
    const msgs = await api.listMessages(activeWorkspace.id, sessionId);
    setMessages(msgs);
  };

  const handleCreateSession = async () => {
    if (!activeWorkspace) return;
    const created = await api.createSession(activeWorkspace.id);
    setSessions((prev) => [created, ...prev]);
    setActiveSessionId(created.id);
    setMessages([]);
  };

  const handleDeleteSession = async (sessionId: string) => {
    if (!activeWorkspace) return;
    await api.deleteSession(activeWorkspace.id, sessionId);
    const remaining = sessions.filter((s) => s.id !== sessionId);
    setSessions(remaining);
    if (activeSessionId === sessionId) {
      if (remaining.length > 0) {
        await handleSelectSession(remaining[0].id);
      } else {
        await handleCreateSession();
      }
    }
  };

  const handleSendMessage = async (query: string) => {
    if (!activeWorkspace || !activeSessionId) return;
    setErrorBanner(null);
    setStreaming(true);
    setStreamingContent("");
    setStreamingCitations([]);

    const optimisticUser: ChatMessage = {
      id: `temp-${Date.now()}`,
      session_id: activeSessionId,
      workspace_id: activeWorkspace.id,
      role: "user",
      content: query,
      rewritten_query: null,
      citations: [],
      metrics: {},
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      await api.streamChat(
        activeWorkspace.id,
        activeSessionId,
        {
          query,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        },
        {
          onCitations: (payload) => {
            setStreamingCitations(payload.citations ?? []);
          },
          onToken: (delta) => {
            setStreamingContent((prev) => prev + delta);
          },
          onError: (message) => {
            setErrorBanner(message);
          },
        }
      );

      const [updatedMsgs, updatedSessions, updatedMetrics] = await Promise.all([
        api.listMessages(activeWorkspace.id, activeSessionId),
        api.listSessions(activeWorkspace.id),
        api.getMetricsSummary(activeWorkspace.id),
      ]);
      setMessages(updatedMsgs);
      setSessions(updatedSessions);
      setMetrics(updatedMetrics);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Chat request failed");
    } finally {
      setStreaming(false);
      setStreamingContent("");
      setStreamingCitations([]);
    }
  };

  const hasReadyDocs = documents.some((d) => d.status === "ready");

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <WorkspaceBar
        workspaces={workspaces}
        activeWorkspace={activeWorkspace}
        metrics={metrics}
        onSelect={(id) => void handleSelectWorkspace(id)}
        onCreate={handleCreateWorkspace}
        onDelete={handleDeleteWorkspace}
      />

      {errorBanner && (
        <div className="flex items-center justify-between border-b border-rose-500/30 bg-rose-500/10 px-5 py-2 text-xs text-rose-300">
          <span>{errorBanner}</span>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="font-medium underline"
          >
            Dismiss
          </button>
        </div>
      )}

      <main className="flex min-h-0 flex-1">
        <div className="w-80 shrink-0">
          <DocumentPanel
            documents={documents}
            selectedDocIds={selectedDocIds}
            uploading={uploading}
            onToggleDoc={(docId) =>
              setSelectedDocIds((prev) =>
                prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
              )
            }
            onClearSelection={() => setSelectedDocIds([])}
            onUploadFiles={handleUploadFiles}
            onDeleteDoc={handleDeleteDoc}
          />
        </div>

        <ChatPane
          sessions={sessions}
          activeSessionId={activeSessionId}
          messages={messages}
          streaming={streaming}
          streamingContent={streamingContent}
          streamingCitations={streamingCitations}
          hasReadyDocs={hasReadyDocs}
          onSelectSession={(id) => void handleSelectSession(id)}
          onCreateSession={handleCreateSession}
          onDeleteSession={handleDeleteSession}
          onSendMessage={handleSendMessage}
        />
      </main>
    </div>
  );
}

export default App;
