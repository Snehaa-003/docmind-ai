import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Loader2,
  Trash2,
  Upload,
} from "lucide-react";
import type { DocumentItem } from "../types/api";

interface DocumentPanelProps {
  documents: DocumentItem[];
  selectedDocIds: string[];
  uploading: boolean;
  onToggleDoc: (docId: string) => void;
  onClearSelection: () => void;
  onUploadFiles: (files: FileList | File[]) => Promise<void>;
  onDeleteDoc: (docId: string) => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentPanel({
  documents,
  selectedDocIds,
  uploading,
  onToggleDoc,
  onClearSelection,
  onUploadFiles,
  onDeleteDoc,
}: DocumentPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files?.length) {
      await onUploadFiles(e.dataTransfer.files);
    }
  };

  return (
    <aside className="flex h-full flex-col border-r border-slate-800 bg-slate-900/40">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Knowledge Base</h2>
          <p className="text-xs text-slate-400">
            {selectedDocIds.length > 0
              ? `Scoped to ${selectedDocIds.length} selected`
              : "Searching all ready documents"}
          </p>
        </div>
        {selectedDocIds.length > 0 && (
          <button
            type="button"
            onClick={onClearSelection}
            className="text-xs text-violet-400 hover:text-violet-300"
          >
            All docs
          </button>
        )}
      </div>

      <div className="p-3">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 py-5 text-center transition ${
            dragging
              ? "border-violet-400 bg-violet-500/10"
              : "border-slate-700 bg-slate-950/60 hover:border-violet-500/50 hover:bg-slate-900"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) {
                void onUploadFiles(e.target.files);
                e.target.value = "";
              }
            }}
          />
          {uploading ? (
            <Loader2 className="mb-2 h-5 w-5 animate-spin text-violet-400" />
          ) : (
            <Upload className="mb-2 h-5 w-5 text-violet-400" />
          )}
          <span className="text-xs font-medium text-slate-200">
            {uploading ? "Uploading..." : "Drop files or click to upload"}
          </span>
          <span className="mt-1 text-[11px] text-slate-500">
            PDF, DOCX, MD, TXT (max 25 MB)
          </span>
        </div>
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto px-3 pb-4">
        {documents.length === 0 ? (
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-4 text-center text-xs text-slate-500">
            No documents in this workspace yet. Upload files above to begin indexing.
          </div>
        ) : (
          documents.map((doc) => {
            const checked = selectedDocIds.includes(doc.id);
            const isReady = doc.status === "ready";
            return (
              <div
                key={doc.id}
                className={`group rounded-xl border p-2.5 transition ${
                  checked
                    ? "border-violet-500/60 bg-violet-500/10"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <input
                    type="checkbox"
                    disabled={!isReady}
                    checked={checked}
                    onChange={() => onToggleDoc(doc.id)}
                    aria-label={`Filter by ${doc.filename}`}
                    className="mt-1 h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 accent-violet-500 disabled:opacity-40"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                      <span
                        title={doc.filename}
                        className="truncate text-xs font-medium text-slate-100"
                      >
                        {doc.filename}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                      <span>{formatBytes(doc.file_size_bytes)}</span>
                      {doc.page_count !== null && <span>• {doc.page_count}p</span>}
                      {isReady && <span>• {doc.chunk_count} chunks</span>}
                    </div>
                    <div className="mt-1.5 flex items-center gap-1.5 text-[11px]">
                      {doc.status === "ready" && (
                        <span className="inline-flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="h-3 w-3" /> Ready
                        </span>
                      )}
                      {(doc.status === "pending" || doc.status === "processing") && (
                        <span className="inline-flex items-center gap-1 text-amber-400">
                          <Loader2 className="h-3 w-3 animate-spin" /> Indexing
                        </span>
                      )}
                      {doc.status === "failed" && (
                        <span
                          title={doc.error_message ?? "Ingestion failed"}
                          className="inline-flex items-center gap-1 text-rose-400"
                        >
                          <AlertCircle className="h-3 w-3" /> Failed
                        </span>
                      )}
                    </div>
                  </div>
                  <button
                    type="button"
                    title={`Delete ${doc.filename}`}
                    onClick={() => void onDeleteDoc(doc.id)}
                    className="rounded-md p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/10 hover:text-rose-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
