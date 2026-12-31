'use client';

import { useEffect, useRef, useState } from 'react';
import Image from 'next/image';
import { Account } from './account';
import { authenticate, exchange } from '@/lib/passkey';
import { ArrowUp, FileText, Plus, Square, X, Trash2, ArrowDown, BookOpen } from 'lucide-react';
import { ApiError, citations, workspaceApi, type Citation, type Turn } from '@/lib/workspace';
import type { DocumentInfo } from '@/lib/api';

const sessionKey = 'forge.activeSession';
type Selection = Citation & { turn: string };
type Panel = 'documents' | 'evidence';
type Pending = { question: string; text: string; stopped: boolean };

function sourceName({ number, source }: Citation) {
  return (
    'Source ' +
    number +
    ', ' +
    source.filename +
    (source.page_number ? ', page ' + source.page_number : '')
  );
}

export default function Workspace({ passkeys }: { passkeys: boolean }) {
  const pointer = useRef(sessionKey);
  const [verifying, setVerifying] = useState(false);
  const [session, setSession] = useState('');
  const [login, setLogin] = useState<{ token: string; keyId: string }>();
  const loginToken = login?.token;
  const recovery = useRef<HTMLInputElement>(null);
  const token = useRef('');
  const [expired, setExpired] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState<Pending | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [panel, setPanel] = useState<Panel | null>(null);
  const [draft, setDraft] = useState('');
  const [jump, setJump] = useState(false);
  const [uncertain, setUncertain] = useState(false);
  const [retry, setRetry] = useState('');
  const active = useRef<AbortController | null>(null);
  const reader = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const editor = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const access = useRef<HTMLInputElement>(null);
  const addButton = useRef<HTMLButtonElement>(null);
  const origin = useRef<HTMLElement | null>(null);
  const inspector = useRef<HTMLElement>(null);
  const drawer = useRef<HTMLDialogElement>(null);
  const asking = busy === 'Preparing answer…';
  const capacity = 3 - docs.length;
  const bytes = docs.reduce((sum, d) => sum + (d.file_size ?? 0), 0);
  const canAsk = docs.length > 0 && !uncertain;
  useEffect(
    () => () => {
      active.current?.abort();
      active.current = null;
      token.current = '';
    },
    []
  );
  useEffect(() => {
    const media = matchMedia('(min-width:1180px)');
    function resize() {
      if (media.matches) setPanel(null);
    }
    media.addEventListener('change', resize);
    return () => media.removeEventListener('change', resize);
  }, []);
  useEffect(() => {
    if (panel) drawer.current?.showModal();
    else drawer.current?.close();
  }, [panel]);
  useEffect(() => {
    const el = reader.current;
    if (!el) return;
    if (follow.current) el.scrollTop = el.scrollHeight;
    else if (el.scrollHeight - el.clientHeight - el.scrollTop > 40) setJump(true);
  }, [turns, pending]);
  useEffect(() => {
    const el = editor.current;
    if (el) {
      el.style.height = 'auto';
      el.style.height = el.scrollHeight + 'px';
    }
  }, [draft, session]);

  async function endLogin() {
    try {
      if (loginToken) await exchange('logout', loginToken);
      setError('');
    } catch {
      setError(
        'Signed out on this device. Server revocation could not be confirmed. Sign in again and use Sign out everywhere.'
      );
    } finally {
      clear();
    }
  }
  function clear(keepLogin = false) {
    if (!keepLogin) setLogin(undefined);
    setExpired(false);
    setSession('');
    setDocs([]);
    setTurns([]);
    setPending(null);
    setSelection(null);
    setPanel(null);
    setDraft('');
    setRetry('');
    setUncertain(false);
    setJump(false);
    follow.current = true;
    token.current = '';
  }
  function handleError(e: unknown) {
    if (e instanceof ApiError && (e.status === 401 || e.sessionUnavailable)) {
      clear(e.sessionUnavailable);
      if (e.sessionUnavailable) {
        sessionStorage.removeItem(pointer.current);
        setExpired(true);
      }
      if (e.status === 401 && access.current) access.current.value = '';
    }
    setError(
      e instanceof ApiError ? e.message : 'Connection lost. Check your connection and try again.'
    );
  }
  async function run(
    label: string,
    work: (api: ReturnType<typeof workspaceApi>, controller: AbortController) => Promise<void>
  ) {
    if (active.current) return;
    const job = new AbortController();
    active.current = job;
    setBusy(label);
    setError('');
    try {
      await work(workspaceApi(token.current, job.signal), job);
    } catch (e) {
      if (active.current === job) handleError(e);
    } finally {
      if (active.current === job) {
        active.current = null;
        setBusy('');
      }
    }
  }
  async function load(
    api: ReturnType<typeof workspaceApi>,
    id: string,
    job: AbortController,
    interruptedQuestion?: string
  ) {
    const [documents, history] = await Promise.all([api.list(id), api.history(id)]);
    if (job !== active.current) return;
    setDocs(documents);
    setTurns(history);
    // A completed reply can arrive in history after the browser lost the terminal event.
    if (
      interruptedQuestion &&
      history.at(-1)?.id !== turns.at(-1)?.id &&
      history.at(-1)?.question === interruptedQuestion
    ) {
      setPending(null);
      setRetry('');
      setDraft((d) => (d === interruptedQuestion ? '' : d));
    }
    setSelection(null);
    setUncertain(false);
  }
  async function signIn(action: 'login' | 'register' | 'recover') {
    if (verifying || busy) return;
    setVerifying(true);
    setError('');
    try {
      const code = action === 'recover' ? (recovery.current?.value.trim() ?? '') : '';
      if (action === 'recover' && !code) {
        setError('Enter an offline recovery code.');
        return;
      }
      const { token: credential, subject, keyId } = await authenticate(action, code);
      if (recovery.current) recovery.current.value = '';
      pointer.current = sessionKey + '.' + subject;
      setLogin({ token: credential, keyId });
      connect(credential);
    } catch (e) {
      setError(
        e instanceof Error && e.name === 'Error'
          ? e.message
          : 'Passkey verification did not finish. Try again.'
      );
    } finally {
      setVerifying(false);
    }
  }
  function connect(credential?: string) {
    if (active.current) return;
    token.current = credential ?? access.current!.value.trim();
    void run('Connecting…', async (api, job) => {
      let id = sessionStorage.getItem(pointer.current);
      if (id) await api.refresh(id);
      else {
        id = await api.create();
        if (job !== active.current) return;
        sessionStorage.setItem(pointer.current, id);
        setExpired(false);
      }
      await load(api, id, job);
      if (job === active.current) setSession(id);
    });
  }
  function reset() {
    if (!confirm('Delete this workspace, its PDFs and all answers?')) return;
    void run('Deleting workspace…', async (api, job) => {
      await api.reset(session);
      if (job !== active.current) return;
      sessionStorage.removeItem(pointer.current);
      await endLogin();
    });
  }
  function changeDocuments(files: File[], remove?: DocumentInfo) {
    if (!session || busy || uncertain || (!files.length && !remove)) return;
    if (
      remove &&
      !confirm(
        'Remove ' + remove.filename + ' from this workspace? Saved answers may retain excerpts.'
      )
    )
      return;
    if (files.length > capacity || files.reduce((n, f) => n + f.size, bytes) > 50 * 1024 * 1024) {
      setError('Choose up to three PDFs totalling 50 MiB per workspace.');
      return;
    }
    if (files.some((f) => !f.name.toLowerCase().endsWith('.pdf') || !f.size)) {
      setError('Choose a nonempty PDF.');
      return;
    }
    void run(remove ? 'Removing PDF…' : 'Adding and indexing…', async (api, job) => {
      try {
        if (remove) await api.remove(remove.id);
        else await api.upload(session, files);
      } catch (e) {
        if (e instanceof ApiError && [400, 401, 413, 422, 429].includes(e.status)) throw e;
        if (job !== active.current) return;
        setUncertain(true);
        await load(api, session, job);
        throw e;
      }
      if (job !== active.current) return;
      setUncertain(true);
      const next = await api.list(session);
      if (job !== active.current) return;
      setDocs(next);
      setUncertain(false);
      setPanel(null);
      requestAnimationFrame(() => {
        if (remove && matchMedia('(min-width:1180px)').matches) addButton.current?.focus();
        else if (next.length) editor.current?.focus();
        else origin.current?.focus();
      });
    });
  }
  function refresh(interruptedQuestion?: string) {
    void run('Checking workspace…', async (api, job) => {
      await load(api, session, job, interruptedQuestion ?? pending?.question);
    });
  }
  function ask() {
    const question = draft.trim();
    if (!question || active.current || busy || !canAsk || question.length > 4000) return;
    follow.current = true;
    setJump(false);
    setDraft('');
    setSelection(null);
    setRetry('');
    setPending({ question, text: '', stopped: false });
    void run('Preparing answer…', async (api, job) => {
      try {
        const answer = await api.ask(session, question, (text) => {
          if (active.current === job) setPending({ question, text, stopped: false });
        });
        if (active.current !== job) return;
        setTurns((list) => [...list, { ...answer, id: answer.turnId ?? crypto.randomUUID(), question }]);
        setPending(null);
      } catch (e) {
        if (active.current !== job) return;
        setDraft((value) => value || question);
        setRetry(question);
        if (e instanceof ApiError && e.status < 500) {
          setPending(null);
          throw e;
        }
        setPending((last) => last && { ...last, stopped: true });
        setUncertain(true);
        // A cancelled POST may have committed. Read the authoritative history before retry.
        active.current = null;
        refresh(question);
      }
    });
  }
  function openPanel(kind: Panel, trigger: HTMLElement) {
    origin.current = trigger;
    if (kind === 'evidence') follow.current = false;
    if (matchMedia('(max-width:1179px)').matches) setPanel(kind);
    else if (kind === 'evidence')
      requestAnimationFrame(() => {
        if (inspector.current) {
          inspector.current.scrollTop = 0;
          inspector.current.focus({ preventScroll: true });
        }
      });
  }
  function closePanel() {
    setPanel(null);
    if (panel !== 'documents') setSelection(null);
    requestAnimationFrame(() => origin.current?.focus());
  }

  const documents = (
    <>
      <div className="railTitle">
        <h2>Documents</h2>
        <span>{docs.length} / 3</span>
      </div>
      <input
        hidden
        ref={picker}
        type="file"
        accept=".pdf,application/pdf"
        multiple
        onChange={(e) => {
          changeDocuments(Array.from(e.target.files ?? []));
          e.target.value = '';
        }}
      />
      <button
        ref={addButton}
        className="addPdf"
        disabled={!!busy || capacity <= 0 || uncertain}
        onClick={() => picker.current?.click()}
      >
        <Plus size={17} /> Add PDF
      </button>
      <p className="note">50 MiB total · 500 pages per PDF</p>
      <ul>
        {docs.map((doc) => (
          <li key={doc.id}>
            <FileText size={18} />
            <div>
              {doc.filename}
              <small>
                {doc.pages ? doc.pages + ' ' + (doc.pages === 1 ? 'page' : 'pages') : ''}
              </small>
            </div>
            <button
              aria-label={'Remove ' + doc.filename}
              disabled={!!busy || uncertain}
              onClick={() => changeDocuments([], doc)}
            >
              <Trash2 size={16} />
            </button>
          </li>
        ))}
      </ul>
    </>
  );
  const evidence = (
    <>
      <div className="railTitle">
        <h2>Cited excerpt</h2>
        {selection && (
          <button aria-label="Close excerpt" onClick={closePanel}>
            <X size={18} />
          </button>
        )}
      </div>
      {selection ? (
        <div className="excerpt" key={selection.turn + selection.source.id}>
          <span className="sourceLabel">Selected source {selection.number}</span>
          <h3>{selection.source.filename}</h3>
          {selection.source.page_number && <small>Page {selection.source.page_number}</small>}
          {!uncertain &&
            selection.source.document_id &&
            !docs.some((d) => d.id === selection.source.document_id) && (
              <p>Original removed · saved excerpt</p>
            )}
          <blockquote>{selection.source.content || 'Excerpt unavailable'}</blockquote>
        </div>
      ) : (
        <p className="note">Select a citation to read its source.</p>
      )}
    </>
  );
  return (
    <div className="workspace">
      <header>
        <a aria-label="Forge Hub" className="wordmark" href="/forge-hub#start">
          <Image alt="" src="/forge-hub/mark.svg" width={28} height={28} unoptimized />
          Forge Hub
        </a>
        {session && (
          <>
            <button className="smallOnly" onClick={(e) => openPanel('documents', e.currentTarget)}>
              Documents ({docs.length})
            </button>
            <button className="reset" disabled={!!busy} onClick={reset}>
              Reset
            </button>
          </>
        )}
        {login && (
          <Account
            keyId={login.keyId}
            token={login.token}
            disabled={!!busy || verifying}
            closeSession={() => {
              clear();
              setError('');
            }}
          />
        )}
        {(session || loginToken) && (
          <button
            disabled={!!busy || verifying}
            onClick={() => void run('Signing out...', endLogin)}
          >
            Sign out
          </button>
        )}
      </header>
      {!session ? (
        <main className="entry">
          <div className="entryArt">
            <Image alt="" src="/forge-hub/photos/archive-reader.jpg" fill unoptimized priority />
            <h1>Ask your PDFs.</h1>
            <p>See the passage behind each answer.</p>
          </div>
          {passkeys ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (loginToken) connect(loginToken);
                else void signIn('login');
              }}
            >
              <h2>Open your workspace</h2>
              <p className="note">
                Use your device to sign in. When generating an answer, the configured provider
                receives your question, relevant chat history and selected passages.
              </p>
              {error && <p role="alert">{error}</p>}
              <button className="solid" disabled={!!busy || verifying}>
                {busy ||
                  (verifying
                    ? 'Verifying…'
                    : expired
                      ? 'Start a new workspace'
                      : loginToken
                        ? 'Retry connection'
                        : 'Sign in with a passkey')}
              </button>
              {!loginToken && (
                <>
                  <button
                    type="button"
                    className="under"
                    style={{ display: 'block', marginTop: 12 }}
                    disabled={!!busy || verifying}
                    onClick={() => void signIn('register')}
                  >
                    Create a passkey
                  </button>
                  <details>
                    <summary>Lost your passkey?</summary>
                    <p>
                      Try a backup passkey first. A recovery code replaces all old keys and signs
                      out every device. Generate new codes in Account afterward.
                    </p>
                    <label htmlFor="recovery">Offline recovery code</label>
                    <input
                      id="recovery"
                      type="password"
                      autoComplete="off"
                      ref={recovery}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          void signIn('recover');
                        }
                      }}
                      maxLength={48}
                    />
                    <button
                      type="button"
                      disabled={!!busy || verifying}
                      onClick={() => void signIn('recover')}
                    >
                      Recover with a new passkey
                    </button>
                  </details>
                </>
              )}
            </form>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                connect();
              }}
            >
              <label htmlFor="access">Workspace access token</label>
              <input
                ref={access}
                id="access"
                required
                type="password"
                autoComplete="off"
                pattern=".*\S.*"
                maxLength={8192}
                disabled={!!busy}
              />
              <p className="note">
                Reconnect after a reload. Only your workspace ID is saved in this tab.
              </p>
              {error && <p role="alert">{error}</p>}
              <button className="solid" disabled={!!busy}>
                {busy || (expired ? 'Start a new workspace' : 'Connect')}
              </button>
            </form>
          )}
        </main>
      ) : (
        <main className="desk">
          <aside
            className="leftRail"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              changeDocuments(Array.from(e.dataTransfer.files));
            }}
          >
            {!panel && documents}
          </aside>
          <section className="reading">
            <div
              className="turns"
              ref={reader}
              onScroll={(e) => {
                const el = e.currentTarget;
                follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 40;
                if (follow.current) setJump(false);
              }}
            >
              {!turns.length && !pending && (
                <div className="empty">
                  <h1>{docs.length ? 'Ask your PDFs.' : 'Start with a PDF.'}</h1>
                  <p>
                    {docs.length
                      ? 'Ask a question about the documents in this workspace.'
                      : 'Add a searchable PDF to ask your first question.'}
                  </p>
                  {!docs.length && (
                    <button
                      className="solid"
                      disabled={!!busy || uncertain}
                      onClick={(e) => {
                        if (matchMedia('(min-width:1180px)').matches) picker.current?.click();
                        else openPanel('documents', e.currentTarget);
                      }}
                    >
                      Add a PDF
                    </button>
                  )}
                </div>
              )}
              {turns.map((turn) => (
                <article key={turn.id}>
                  <h2>{turn.question}</h2>
                  {turn.extractive && !turn.refusal && <small>Extracted passages</small>}
                  <p>
                    {citations(
                      turn.text.replace(/^Evidence excerpts \(local extractive fallback\):\s*/, ''),
                      turn.refusal ? [] : turn.sources
                    ).map((part, i) =>
                      typeof part === 'string' ? (
                        turn.extractive ? (
                          part
                        ) : (
                          part
                            .split(/(\*\*[^*\n]+\*\*)/g)
                            .map((piece, j) =>
                              j % 2 ? <strong key={j}>{piece.slice(2, -2)}</strong> : piece
                            )
                        )
                      ) : (
                        <button
                          key={i}
                          className="reference"
                          aria-label={sourceName(part)}
                          aria-pressed={
                            selection?.turn === turn.id && selection.source.id === part.source.id
                          }
                          onClick={(e) => {
                            setSelection({ ...part, turn: turn.id });
                            openPanel('evidence', e.currentTarget);
                          }}
                        >
                          [{part.number}]
                        </button>
                      )
                    )}
                  </p>
                  {turn.refusal && (
                    <button className="under" onClick={() => editor.current?.focus()}>
                      Ask another question
                    </button>
                  )}
                </article>
              ))}
              {pending && (
                <article>
                  <h2>{pending.question}</h2>
                  <p>{pending.text}</p>
                  {pending.stopped && (
                    <>
                      <small role="status">Answer interrupted</small>
                      <button
                        className="under"
                        disabled={!!busy || uncertain}
                        onClick={() => {
                          if (
                            !draft ||
                            draft === pending.question ||
                            confirm('Replace your current draft?')
                          ) {
                            setDraft(pending.question);
                            editor.current?.focus();
                          }
                        }}
                      >
                        Review question
                      </button>
                    </>
                  )}
                </article>
              )}
            </div>
            <form
              className="compose"
              onSubmit={(e) => {
                e.preventDefault();
                ask();
              }}
            >
              {jump && (
                <button
                  type="button"
                  className="jump"
                  onClick={() => {
                    follow.current = true;
                    reader.current!.scrollTop = reader.current!.scrollHeight;
                    setJump(false);
                  }}
                >
                  <ArrowDown size={14} />
                  Jump to latest
                </button>
              )}
              <div role="status">
                {asking && pending?.text
                  ? 'Writing answer…'
                  : busy || (!pending && turns.length ? 'Answer available' : '')}
              </div>
              {error && <p role="alert">{error}</p>}
              {uncertain && !busy && (
                <button className="under" type="button" onClick={() => refresh()}>
                  Check workspace
                </button>
              )}
              <label htmlFor="question">
                Ask about {docs.length === 1 ? 'this PDF' : 'these PDFs'}
              </label>
              <div className="box">
                <textarea
                  id="question"
                  ref={editor}
                  value={draft}
                  rows={1}
                  disabled={!canAsk}
                  maxLength={4000}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder={docs.length ? 'Write your question…' : 'Add a PDF first'}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      ask();
                    }
                  }}
                />
                {asking ? (
                  <button
                    type="button"
                    key="stop"
                    aria-label="Stop answer"
                    onClick={() => active.current?.abort()}
                  >
                    <Square size={16} fill="currentColor" />
                  </button>
                ) : (
                  <button
                    key="send"
                    className="solid"
                    type="submit"
                    aria-label={
                      retry && draft.trim() === retry ? 'Retry question' : 'Send question'
                    }
                    disabled={!draft.trim() || !!busy || !canAsk}
                  >
                    {retry && draft.trim() === retry ? 'Retry' : <ArrowUp size={20} />}
                  </button>
                )}
              </div>
            </form>
          </section>
          <aside
            className="rightRail"
            ref={inspector}
            tabIndex={-1}
            onKeyDown={(e) => {
              if (e.key === 'Escape') closePanel();
            }}
          >
            {!panel && evidence}
          </aside>
          <dialog
            ref={drawer}
            aria-label={panel === 'documents' ? 'Documents' : 'Cited excerpt'}
            onCancel={(e) => {
              e.preventDefault();
              closePanel();
            }}
          >
            {panel === 'documents' ? (
              <>
                <button className="dismiss" aria-label="Close documents" onClick={closePanel}>
                  <X size={18} />
                </button>
                {documents}
                {error && <p role="alert">{error}</p>}
                <p role="status">{busy}</p>
              </>
            ) : panel === 'evidence' ? (
              evidence
            ) : null}
          </dialog>
        </main>
      )}
    </div>
  );
}
