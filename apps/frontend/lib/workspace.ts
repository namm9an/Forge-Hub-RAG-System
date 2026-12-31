import type { DocumentInfo } from './api';

const base = (
  process.env.NEXT_PUBLIC_WORKSPACE_API ||
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  'http://localhost:8000'
).replace(/\/$/, '');
export type Source = {
  id: string;
  document_id?: string | null;
  filename?: string | null;
  page_number?: number | null;
  content?: string | null;
};
export type Citation = { number: number; source: Source };
type Answer = {
  turnId?: string;
  text: string;
  sources: Source[];
  refusal: boolean;
  extractive: boolean;
};
export type Turn = Answer & { id: string; question: string };
type History = {
  id: string;
  user_message: string;
  assistant_message: string;
  source_documents?: Source[] | null;
};
const refusal = 'The provided documents do not contain sufficient context to answer this question.';
const extracted = 'Evidence excerpts (local extractive fallback):';

export class ApiError extends Error {
  status: number;
  sessionUnavailable: boolean;
  constructor(status: number, message: string, sessionUnavailable = false) {
    super(message);
    this.status = status;
    this.sessionUnavailable = sessionUnavailable;
  }
}
export async function request(token: string, path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  headers.set('Authorization', 'Bearer ' + token);
  const response = await fetch(base + '/api' + path, {
    ...options,
    headers,
    cache: 'no-store',
    redirect: 'error',
    credentials: 'omit',
  });
  if (response.ok) return response;
  const { status } = response;
  const detail = (await response.json().catch(() => null))?.detail;
  const wait = response.headers.get('Retry-After');
  let message = 'The workspace is unavailable. Please try again.';
  if (status === 401) message = 'Access expired or invalid. Connect again.';
  if (status === 404)
    message =
      detail === 'Document not found'
        ? 'Document not found.'
        : 'This workspace expired or is unavailable.';
  if (status === 503 && detail === 'PDF workers are busy')
    message = 'Both PDF readers are busy. Wait a moment, then add the file again.';
  if (status === 503 && detail === 'PDF processing timed out')
    message = 'The PDF took longer than 60 seconds to read. Try a smaller file.';
  if (status === 429) {
    message =
      detail === 'Active session quota reached'
        ? 'Active workspace quota reached. Close an existing session or wait for it to expire.'
        : wait && /^\d+$/.test(wait)
          ? 'Workspace is busy. Try again in ' + Number(wait) + ' seconds.'
          : 'Workspace is busy. Try again shortly.';
  }
  if ([400, 413, 422].includes(status))
    message = typeof detail === 'string' ? detail : 'Check the file or question and try again.';
  throw new ApiError(status, message, status === 404 && detail === 'Session not found');
}

export function historyTurns(messages: History[]): Turn[] {
  return messages
    .slice()
    .reverse()
    .map((m) => ({
      id: m.id,
      question: m.user_message,
      text: m.assistant_message,
      sources: m.source_documents ?? [],
      refusal: m.assistant_message.trim() === refusal,
      extractive: m.assistant_message.startsWith(extracted),
    }));
}

export function citations(text: string, sources: Source[]): (string | Citation)[] {
  const refs = new Map<string, Citation>();
  const parts: (string | Citation)[] = [];
  let start = 0;
  for (const match of text.matchAll(/[【\[]Doc: [^\n\]】]+[】\]]/gu)) {
    const tag = match[0].slice(1, -1);
    const source = sources.find(
      (s) =>
        s.id &&
        s.filename &&
        tag === 'Doc: ' + s.filename + ', Page: ' + (s.page_number ?? 'None') + ', Chunk: ' + s.id
    );
    if (!source) continue;
    if (!refs.has(source.id)) refs.set(source.id, { source, number: refs.size + 1 });
    parts.push(text.slice(start, match.index), refs.get(source.id)!);
    start = match.index! + match[0].length;
  }
  return [...parts, text.slice(start)];
}

// Network reads may end inside a UTF-8 character, a CRLF pair or an event.
export async function readAnswer(
  body: ReadableStream<Uint8Array>,
  update: (text: string) => void
): Promise<Answer> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = '',
    text = '';
  const interrupted = new Error('Answer interrupted.');
  try {
    while (true) {
      const { done, value } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      if (done) throw interrupted;
      const frames = pending.split(/\r?\n\r?\n/);
      pending = frames.pop()!;
      for (const frame of frames) {
        const lines = frame.split(/\r?\n/);
        const type = lines
          .find((line) => line.startsWith('event:'))
          ?.slice(6)
          .trim();
        const data = lines
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
          .join('\n');
        if (!data) continue;
        if (type === 'error' || data === '[DONE]') throw interrupted;
        const payload = JSON.parse(data);
        if (payload.error) throw interrupted;
        if (type === 'metadata') continue;
        if (type === 'complete') {
          if (payload.complete !== true || !Array.isArray(payload.sources) || !text.trim())
            throw interrupted;
          const refused =
            payload.refusal === true ||
            payload.generation_backend === 'refusal' ||
            text.trim() === refusal;
          return {
            text,
            turnId: typeof payload.turn_id === 'string' ? payload.turn_id : undefined,
            sources: refused ? [] : payload.sources,
            refusal: refused,
            extractive: payload.generation_backend === 'extractive_fallback',
          };
        }
        if (typeof payload.token === 'string') {
          text += payload.token;
          // A tag can span multiple events. Only the terminal sources can turn it into a link.
          update(
            text
              .replace(/[【\[]Doc:[^\n\]】]*(?:[】\]]|$)|[【\[](?:D(?:oc?)?)?$/gu, '')
              .replace(/\*\*/g, '')
          );
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export function workspaceApi(token: string, signal: AbortSignal) {
  const call = (path: string, init: RequestInit = {}) => request(token, path, { signal, ...init });
  const scope = (id: string) => '?session_id=' + encodeURIComponent(id);
  async function page(path: string, id: string, limit: number, cursor?: string) {
    const params = new URLSearchParams({ session_id: id, limit: String(limit) });
    if (cursor) params.set('cursor', cursor);
    const response = await call(path + '?' + params.toString());
    const data = await response.json();
    if (cursor && data.next_cursor === cursor) throw new Error('Page did not advance');
    return data;
  }
  async function documents(id: string, cursor?: string) {
    const data = await page('/documents', id, 3, cursor);
    return { items: data.documents as DocumentInfo[], next: (data.next_cursor as string) || null };
  }
  return {
    async create(): Promise<string> {
      return (await (await call('/sessions', { method: 'POST' })).json()).session_id;
    },
    refresh: (id: string) => call('/sessions/refresh' + scope(id), { method: 'POST' }),
    reset: (id: string) => call('/sessions/' + encodeURIComponent(id), { method: 'DELETE' }),
    documents,
    async list(id: string) {
      return (await documents(id)).items;
    },
    async history(id: string, cursor?: string) {
      const data = await page('/chat/history', id, 20, cursor);
      return { items: historyTurns(data.messages), next: (data.next_cursor as string) || null };
    },
    async upload(id: string, files: File[]) {
      const body = new FormData();
      for (const file of files) body.append('files', file);
      body.append('session_id', id);
      const response = await call('/documents/upload', { method: 'POST', body });
      const { documents, session_id } = await response.json();
      const originals = new Map<string, File>();
      // The upload endpoint returns one ID per file in request order. Names alone are not unique.
      if (session_id === id && Array.isArray(documents) && documents.length === files.length) {
        documents.forEach((doc, i) => {
          if (typeof doc?.document_id === 'string' && doc.filename === files[i].name)
            originals.set(doc.document_id, files[i]);
        });
      }
      return originals;
    },
    remove: (id: string) => call('/documents/' + encodeURIComponent(id), { method: 'DELETE' }),
    async ask(id: string, query: string, update: (text: string) => void) {
      const response = await call('/chat/stream', {
        method: 'POST',
        headers: { Accept: 'text/event-stream', 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: id, query, stream_format: 'sse' }),
      });
      if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream'))
        throw new Error('Answer interrupted.');
      return readAnswer(response.body, update);
    },
  };
}

// A sample has its own server session. Never index the guides in a personal collection.
export async function openSample(
  api: ReturnType<typeof workspaceApi>,
  personal: string,
  signal: AbortSignal
) {
  const files = await Promise.all(
    ['search-guide.pdf', 'citation-guide.pdf'].map(async (name) => {
      const response = await fetch('/forge-hub/samples/' + name, { signal, redirect: 'error' });
      if (!response.ok) throw new Error('Sample unavailable');
      const blob = await response.blob();
      if ((await blob.slice(0, 5).text()) !== '%PDF-') throw new Error('Invalid sample');
      return new File([blob], name, { type: 'application/pdf' });
    })
  );
  const id = await api.create();
  if (!id || id === personal) throw new Error('Sample session unavailable');
  try {
    const originals = await api.upload(id, files);
    const docs = await api.list(id);
    if (
      docs.length !== files.length ||
      originals.size !== files.length ||
      docs.some((d) => originals.get(d.id)?.name !== d.filename)
    )
      throw new Error('Incomplete sample');
    return { id, docs, originals };
  } catch (error) {
    // A disconnected session also expires on the server.
    await api.reset(id).catch(() => {});
    throw error;
  }
}
