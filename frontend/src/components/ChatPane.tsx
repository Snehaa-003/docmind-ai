import { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Clock,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import type { ChatMessage, ChatSession, Citation } from "../types/api";

interface ChatPaneProps {
  sessions: ChatSession[];
  activeSessionId: string | null;
  messages: ChatMessage[];
  streaming: boolean;
  streamingContent: string;
  streamingCitations: Citation[];
  hasReadyDocs: boolean;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onSendMessage: (query: string) => Promise<void>;
}

function CitationList({ citations }: { citations: Citation[] }) {
  const [expanded, setExpanded] = useState(false);
  if (!citations.length) return null;

  return (
    <div className="mt-3 border-t border-slate-800/80 pt-2.5">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-violet-300 hover:text-violet-200"
      >
        <BookOpen className="h-3.5 w-3.5" />
        {citations.length} {citations.length === 1 ? "Source" : "Sources"}
        {expanded ? (
          <ChevronUp className="h-3.5 w-3.5" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5" />
        )}
      </button>

      {expanded && (
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {citations.map((cit) => (
            <div
              key={`${cit.chunk_id}-${cit.rank}`}
              className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-semibold text-slate-200">
                  [{cit.rank}] {cit.filename}
                </span>
                <span className="shrink-0 rounded bg-violet-500/15 px-1.5 py-0.5 font-mono text-[10px] text-violet-300">
                  {cit.score.toFixed(2)}
                </span>
              </div>
              {(cit.page_number !== null || cit.section_title) && (
                <div className="mt-0.5 text-[11px] text-slate-400">
                  {cit.page_number !== null ? `Page ${cit.page_number}` : ""}
                  {cit.page_number !== null && cit.section_title ? " • " : ""}
                  {cit.section_title ?? ""}
                </div>
              )}
              <p className="mt-1.5 line-clamp-3 text-[11px] leading-relaxed text-slate-400">
                {cit.excerpt}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChatPane({
  sessions,
  activeSessionId,
  messages,
  streaming,
  streamingContent,
  streamingCitations,
  hasReadyDocs,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
  onSendMessage,
}: ChatPaneProps) {
  const [input, setInput] = useState("");
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingContent]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || streaming) return;
    setInput("");
    await onSendMessage(trimmed);
  };

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col bg-slate-950">
      {/* Session tab bar */}
      <div className="flex items-center gap-2 overflow-x-auto border-b border-slate-800 bg-slate-900/30 px-4 py-2">
        <button
          type="button"
          onClick={() => void onCreateSession()}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-violet-600/90 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-violet-500"
        >
          <MessageSquarePlus className="h-3.5 w-3.5" />
          New Chat
        </button>

        <div className="flex items-center gap-1.5 overflow-x-auto">
          {sessions.map((sess) => {
            const active = sess.id === activeSessionId;
            return (
              <div
                key={sess.id}
                className={`group flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
                  active
                    ? "border-violet-500/60 bg-violet-500/15 text-slate-100"
                    : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectSession(sess.id)}
                  className="max-w-40 truncate"
                >
                  {sess.title}
                </button>
                <button
                  type="button"
                  title="Delete chat session"
                  onClick={() => void onDeleteSession(sess.id)}
                  className="rounded p-0.5 text-slate-500 opacity-0 hover:text-rose-400 group-hover:opacity-100"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {/* Messages area */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        <div className="mx-auto max-w-3xl space-y-5">
          {messages.length === 0 && !streaming ? (
            <div className="mt-16 flex flex-col items-center text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-violet-500/15 text-violet-400">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="text-lg font-semibold text-slate-100">
                Ask across your documents
              </h2>
              <p className="mt-1.5 max-w-md text-sm text-slate-400">
                {hasReadyDocs
                  ? "Queries run hybrid FAISS + BM25 search with FlashRank reranking and inline citations."
                  : "Upload PDF, DOCX, Markdown, or TXT documents in the left panel to get grounded answers."}
              </p>
            </div>
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === "user";
              const totalMs = msg.metrics?.timings_ms?.total;
              const inTok = msg.metrics?.tokens?.input_tokens;
              const outTok = msg.metrics?.tokens?.output_tokens;
              return (
                <div
                  key={msg.id}
                  className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                      isUser
                        ? "bg-gradient-to-br from-violet-600 to-fuchsia-600 text-white"
                        : "border border-slate-800 bg-slate-900/80 text-slate-100"
                    }`}
                  >
                    <div className="whitespace-pre-wrap">{msg.content}</div>

                    {!isUser && <CitationList citations={msg.citations ?? []} />}

                    {!isUser && totalMs !== undefined && (
                      <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-500">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" />
                          {Math.round(totalMs)} ms
                        </span>
                        {(inTok !== undefined || outTok !== undefined) && (
                          <span>
                            {inTok ?? 0} in / {outTok ?? 0} out tokens
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {streaming && (
            <div className="flex justify-start">
              <div className="max-w-[85%] rounded-2xl border border-violet-500/30 bg-slate-900/90 px-4 py-3 text-sm leading-relaxed text-slate-100">
                <div className="whitespace-pre-wrap">
                  {streamingContent || (
                    <span className="inline-flex items-center gap-2 text-slate-400">
                      Retrieving & reranking context...
                    </span>
                  )}
                  <span className="ml-1 inline-block h-4 w-1.5 animate-pulse bg-violet-400 align-middle" />
                </div>
                <CitationList citations={streamingCitations} />
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Input box */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 bg-slate-900/40 px-4 py-3"
      >
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void handleSubmit(e);
              }
            }}
            placeholder={
              hasReadyDocs
                ? "Ask a question about your documents... (Enter to send)"
                : "Upload a document first or ask a question..."
            }
            className="max-h-36 min-h-[44px] flex-1 resize-none rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-violet-500"
          />
          <button
            type="submit"
            disabled={streaming || !input.trim()}
            className="inline-flex h-[44px] items-center gap-1.5 rounded-xl bg-violet-600 px-4 text-sm font-medium text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            Send
          </button>
        </div>
      </form>
    </div>
  );
}
