export interface Workspace {
  id: string;
  owner_id: string;
  name: string;
  slug: string;
  embedding_model: string;
  embedding_dim: number;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceDetail extends Workspace {
  document_count: number;
  ready_document_count: number;
  chunk_count: number;
}

export type DocumentStatus = "pending" | "processing" | "ready" | "failed";

export interface DocumentItem {
  id: string;
  workspace_id: string;
  filename: string;
  mime_type: string;
  file_size_bytes: number;
  sha256_hash: string;
  status: DocumentStatus;
  error_message: string | null;
  page_count: number | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface Citation {
  rank: number;
  chunk_id: number;
  document_id: string;
  filename: string;
  page_number: number | null;
  section_title: string | null;
  score: number;
  rrf_score: number;
  excerpt: string;
}

export interface MessageMetrics {
  timings_ms?: Record<string, number>;
  tokens?: {
    input_tokens?: number;
    output_tokens?: number;
  };
}

export interface ChatSession {
  id: string;
  workspace_id: string;
  user_id: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  workspace_id: string;
  role: "user" | "assistant";
  content: string;
  rewritten_query: string | null;
  citations: Citation[];
  metrics: MessageMetrics;
  created_at: string;
}

export interface MetricsSummary {
  workspace_id: string;
  query_count: number;
  avg_total_ms: number;
  p50_total_ms: number;
  p95_total_ms: number;
  avg_rerank_ms: number;
  avg_llm_ttft_ms: number;
  total_input_tokens: number;
  total_output_tokens: number;
}

export interface StreamCallbacks {
  onCitations?: (payload: { rewritten_query: string; citations: Citation[] }) => void;
  onToken?: (delta: string) => void;
  onMetrics?: (payload: {
    message_id: string;
    timings_ms: Record<string, number>;
    tokens: { input_tokens?: number; output_tokens?: number };
  }) => void;
  onDone?: () => void;
  onError?: (message: string) => void;
}
