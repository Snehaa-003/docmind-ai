import { useState } from "react";
import { Activity, FolderPlus, Layers, Trash2 } from "lucide-react";
import type { MetricsSummary, Workspace, WorkspaceDetail } from "../types/api";

interface WorkspaceBarProps {
  workspaces: Workspace[];
  activeWorkspace: WorkspaceDetail | null;
  metrics: MetricsSummary | null;
  onSelect: (workspaceId: string) => void;
  onCreate: (name: string) => Promise<void>;
  onDelete: (workspaceId: string) => Promise<void>;
}

export function WorkspaceBar({
  workspaces,
  activeWorkspace,
  metrics,
  onSelect,
  onCreate,
  onDelete,
}: WorkspaceBarProps) {
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || submitting) return;
    setSubmitting(true);
    try {
      await onCreate(name.trim());
      setName("");
      setCreating(false);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/80 px-5 py-3 backdrop-blur">
      <div className="flex items-center gap-3">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-sm">
          <Layers className="h-5 w-5" />
        </div>
        <div>
          <h1 className="text-base font-semibold tracking-tight text-slate-100">
            DocMind AI
          </h1>
          <p className="text-xs text-slate-400">
            Hybrid FAISS + BM25 • FlashRank • Gemini
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2.5">
        {activeWorkspace && (
          <div className="hidden items-center gap-3 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs text-slate-300 md:flex">
            <span>
              <strong className="text-slate-100">
                {activeWorkspace.ready_document_count}
              </strong>
              /{activeWorkspace.document_count} docs
            </span>
            <span className="text-slate-600">•</span>
            <span>
              <strong className="text-slate-100">{activeWorkspace.chunk_count}</strong>{" "}
              chunks
            </span>
            {metrics && metrics.query_count > 0 && (
              <>
                <span className="text-slate-600">•</span>
                <span className="inline-flex items-center gap-1 text-emerald-400">
                  <Activity className="h-3.5 w-3.5" />
                  p50 {Math.round(metrics.p50_total_ms)}ms ({metrics.query_count} queries)
                </span>
              </>
            )}
          </div>
        )}

        <select
          aria-label="Active workspace"
          value={activeWorkspace?.id ?? ""}
          onChange={(e) => onSelect(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 outline-none focus:border-violet-500"
        >
          {workspaces.map((ws) => (
            <option key={ws.id} value={ws.id}>
              {ws.name}
            </option>
          ))}
        </select>

        {creating ? (
          <form onSubmit={handleSubmit} className="flex items-center gap-1.5">
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Workspace name..."
              autoFocus
              className="w-44 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 outline-none focus:border-violet-500"
            />
            <button
              type="submit"
              disabled={submitting || !name.trim()}
              className="rounded-lg bg-violet-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-violet-500 disabled:opacity-50"
            >
              Add
            </button>
            <button
              type="button"
              onClick={() => setCreating(false)}
              className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-sm text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
          </form>
        ) : (
          <button
            type="button"
            onClick={() => setCreating(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm font-medium text-slate-200 hover:border-violet-500/60 hover:bg-slate-800"
          >
            <FolderPlus className="h-4 w-4 text-violet-400" />
            New
          </button>
        )}

        {activeWorkspace && workspaces.length > 1 && (
          <button
            type="button"
            title="Delete current workspace"
            onClick={() => onDelete(activeWorkspace.id)}
            className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-400"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        )}
      </div>
    </header>
  );
}
