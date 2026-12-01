'use client';

import { useCallback, useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { ArrowLeft, MessageSquareText, Search, Loader2 } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { useSidebar } from '@/components/Sidebar/SidebarProvider';

interface Source {
  number: number;
  meetingId: string;
  meetingTitle: string;
  meetingDate: string;
  kind: 'transcript' | 'summary';
  startTime: number | null;
  text: string;
  score: number;
}

interface AskResult {
  answer: string | null;
  error: string | null;
  sources: Source[];
}

interface SearchStatus {
  modelDownloaded: boolean;
  meetings: number;
  indexedMeetings: number;
  passages: number;
}

const EXAMPLES = [
  'What did we decide about pricing?',
  'Which action items were assigned to me last week?',
  'When is the next release planned?',
];

function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}` : `${m}:${String(sec).padStart(2, '0')}`;
}

// "Ask your meetings": local semantic search over transcripts and summaries, answered by the
// summary model with numbered citations.
export default function AskPage() {
  const router = useRouter();
  const { setCurrentMeeting } = useSidebar();
  const [question, setQuestion] = useState('');
  const [asked, setAsked] = useState('');
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState('');
  const [result, setResult] = useState<AskResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<SearchStatus | null>(null);

  const refreshStatus = useCallback(() => {
    invoke<SearchStatus>('search_status').then(setStatus).catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    refreshStatus();
    const unlistenDownload = listen<{ downloaded: number; total: number }>('search-model-download-progress', e =>
      setPhase(`Downloading the search model… ${Math.round((e.payload.downloaded / e.payload.total) * 100)}%`)
    );
    const unlistenIndex = listen<{ done: number; total: number }>('search-index-progress', e =>
      setPhase(e.payload.done < e.payload.total ? `Indexing meetings… ${e.payload.done} of ${e.payload.total}` : 'Searching…')
    );
    return () => {
      unlistenDownload.then(fn => fn());
      unlistenIndex.then(fn => fn());
    };
  }, [refreshStatus]);

  const ask = async (q: string) => {
    const text = q.trim();
    if (!text || busy) return;
    setBusy(true);
    setAsked(text);
    setResult(null);
    setError(null);
    setPhase('Searching…');
    try {
      const r = await invoke<AskResult>('search_ask', { question: text });
      setResult(r);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
      setPhase('');
      refreshStatus();
    }
  };

  const openMeeting = (source: Source) => {
    setCurrentMeeting({ id: source.meetingId, title: source.meetingTitle });
    router.push(`/meeting-details?id=${source.meetingId}`);
  };

  // Turn [3] citations into links that scroll to the source.
  const linkify = (markdown: string) => markdown.replace(/\[(\d+)\]/g, (_, n) => `[[${n}]](#source-${n})`);

  return (
    <div className="h-screen bg-gray-50 flex flex-col">
      <div className="border-b border-gray-200 bg-gray-50">
        <div className="max-w-4xl mx-auto px-8 py-6 flex items-center gap-4">
          <button onClick={() => router.back()} className="flex items-center gap-2 text-gray-600 hover:text-gray-900">
            <ArrowLeft className="w-5 h-5" />
            <span>Back</span>
          </button>
          <h1 className="text-3xl font-bold flex items-center gap-2">
            <MessageSquareText className="w-7 h-7 text-blue-600" /> Ask your meetings
          </h1>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto">
        <div className="max-w-4xl mx-auto px-8 py-6">
          <form
            onSubmit={e => {
              e.preventDefault();
              ask(question);
            }}
            className="flex gap-2"
          >
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-gray-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                autoFocus
                value={question}
                onChange={e => setQuestion(e.target.value)}
                placeholder="Ask anything about your past meetings…"
                className="w-full rounded-lg border border-gray-300 bg-white pl-9 pr-3 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>
            <button
              type="submit"
              disabled={busy || !question.trim()}
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              Ask
            </button>
          </form>

          <p className="mt-2 text-xs text-gray-500">
            Searches your transcripts and summaries on this computer, then your summary model writes the answer.
            {status && ` ${status.indexedMeetings} of ${status.meetings} meetings indexed.`}
            {status && !status.modelDownloaded && ' The first question downloads a 135 MB search model.'}
          </p>

          {!asked && (
            <div className="mt-6 flex flex-wrap gap-2">
              {EXAMPLES.map(example => (
                <button
                  key={example}
                  onClick={() => {
                    setQuestion(example);
                    ask(example);
                  }}
                  className="rounded-full border border-gray-300 bg-white px-3 py-1 text-xs text-gray-700 hover:bg-gray-100"
                >
                  {example}
                </button>
              ))}
            </div>
          )}

          {busy && (
            <div className="mt-8 flex items-center gap-2 text-sm text-gray-600">
              <Loader2 className="w-4 h-4 animate-spin" /> {phase || 'Thinking…'}
            </div>
          )}

          {error && <div className="mt-6 rounded-lg bg-red-50 p-4 text-sm text-red-700">{error}</div>}

          {result && (
            <div className="mt-6 space-y-6">
              <div className="rounded-lg border border-gray-200 bg-white p-5">
                <p className="text-xs font-medium uppercase tracking-wide text-gray-500 mb-2">{asked}</p>
                {result.answer ? (
                  <div className="prose prose-sm max-w-none">
                    <ReactMarkdown>{linkify(result.answer)}</ReactMarkdown>
                  </div>
                ) : (
                  <p className="text-sm text-amber-700">
                    {result.error ?? 'No answer.'}
                    {result.sources.length > 0 && ' The most relevant passages are below.'}
                  </p>
                )}
                {result.answer && (
                  <p className="mt-3 text-xs text-gray-400">
                    Generated from your meetings by a small local model. Check the sources for exact wording.
                  </p>
                )}
              </div>

              {result.sources.length > 0 && (
                <div>
                  <h2 className="text-sm font-semibold text-gray-700 mb-2">Sources</h2>
                  <ol className="space-y-2">
                    {result.sources.map(source => (
                      <li key={source.number} id={`source-${source.number}`} className="rounded-lg border border-gray-200 bg-white p-3">
                        <button onClick={() => openMeeting(source)} className="text-left w-full">
                          <div className="flex items-center gap-2 text-xs text-gray-500">
                            <span className="font-semibold text-blue-700">[{source.number}]</span>
                            <span className="font-medium text-gray-800">{source.meetingTitle}</span>
                            <span>{source.meetingDate}</span>
                            {source.startTime !== null ? <span>at {clock(source.startTime)}</span> : <span>summary</span>}
                          </div>
                          <p className="mt-1 text-sm text-gray-700 whitespace-pre-line line-clamp-4">{source.text}</p>
                        </button>
                      </li>
                    ))}
                  </ol>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
