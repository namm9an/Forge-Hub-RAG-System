'use client';
import { useRef, useState } from 'react';
import { confirmChange, exchange } from '@/lib/passkey';

type Details = {
  subject: string;
  role: string;
  key: string;
  id: string;
  codeVersion: string;
  setupAvailable: boolean;
  keys: { key: string }[];
  sessions: { id: string; expires: number }[];
  people: { subject: string; role: string; suspended: number }[];
};

export function Account({
  token,
  keyId,
  disabled,
  closeSession,
}: {
  token: string;
  keyId: string;
  disabled: boolean;
  closeSession: () => void;
}) {
  const panel = useRef<HTMLDialogElement>(null);
  const [info, setInfo] = useState<Details>();
  const [codes, setCodes] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function run(action: string, target = '', value = '', code = '') {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      if (action === 'logoutAll') {
        await exchange(action, token);
        closeSession();
        return;
      }
      if (action === 'revoke') await exchange(action, token, { target });
      else if (action !== 'info') {
        const result = await confirmChange(token, keyId, action, target, value, code);
        if (result.codes) {
          setCodes(result.codes);
          setInfo((previous) => previous && { ...previous, codeVersion: result.codeVersion });
        }
      }
      setInfo(await exchange('info', token));
    } catch (e) {
      setError(
        e instanceof Error && e.name === 'Error'
          ? e.message
          : 'Verification did not finish. Try again.'
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <button
        disabled={disabled || busy}
        onClick={() => {
          setInfo(undefined);
          panel.current?.showModal();
          void run('info');
        }}
      >
        Account
      </button>
      <dialog
        className="account"
        ref={panel}
        aria-label="Account security"
        onCancel={(e) => {
          if (busy) e.preventDefault();
        }}
        onClose={() => {
          setCodes([]);
          setInfo(undefined);
          setError('');
        }}
      >
        <button className="dismiss" disabled={busy} onClick={() => panel.current?.close()}>
          Close
        </button>
        <h2>Account security</h2>
        {error && <p role="alert">{error}</p>}
        {busy && <p role="status">Checking access…</p>}
        {codes.length > 0 && (
          <section role="status">
            <h3>Save these codes offline now</h3>
            <p>
              They appear only once. Using one replaces all passkeys, ends every session and
              invalidates the remaining codes.
            </p>
            {codes.map((code) => (
              <code key={code}>{code}</code>
            ))}
            <button onClick={() => setCodes([])}>I saved my codes</button>
          </section>
        )}
        {info && (
          <fieldset disabled={busy}>
            <p>
              {info.role} · Account {info.subject.slice(0, 12)}
            </p>
            {info.setupAvailable && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const field = e.currentTarget.elements.namedItem('setup') as HTMLInputElement;
                  void run('owner', '', '', field.value);
                  field.value = '';
                }}
              >
                <label>
                  Owner setup code
                  <input name="setup" type="password" required autoComplete="off" maxLength={48} />
                </label>
                <button type="submit">Verify owner access</button>
              </form>
            )}
            <h3>Passkeys</h3>
            {info.keys.map(({ key }) => (
              <div key={key}>
                {key.slice(0, 12)}{' '}
                {key === info.key ? (
                  '· Current'
                ) : (
                  <button
                    onClick={() => {
                      if (
                        confirm(
                          'Remove this passkey and end its sessions? Use your current passkey to confirm.'
                        )
                      )
                        void run('remove', key);
                    }}
                  >
                    Remove
                  </button>
                )}
              </div>
            ))}
            <button onClick={() => void run('backup')}>Add a backup passkey</button>
            <h3>Offline recovery</h3>
            <p>Without a spare passkey or recovery code, you could lose access.</p>
            <button
              onClick={() => {
                if (!info.codeVersion || confirm('Replace all existing recovery codes?'))
                  void run('codes', '', info.codeVersion);
              }}
            >
              {info.codeVersion ? 'Replace recovery codes' : 'Generate recovery codes'}
            </button>
            <h3>Active sessions</h3>
            {info.sessions.map((s) => (
              <div key={s.id}>
                Expires {new Date(s.expires * 1000).toLocaleTimeString()}{' '}
                {s.id === info.id ? (
                  '· Here'
                ) : (
                  <button onClick={() => void run('revoke', s.id)}>
                    Sign out {s.id.slice(0, 6)}
                  </button>
                )}
              </div>
            ))}
            <button onClick={() => void run('logoutAll')}>Sign out everywhere</button>
            {info.role !== 'member' && (
              <>
                <h3>Manage accounts</h3>
                <p>Documents and chats stay private.</p>
                {info.people.map((person) => (
                  <div key={person.subject}>
                    <p>
                      {person.subject.slice(0, 12)} · {person.role}{' '}
                      {person.suspended ? '· Suspended' : ''}
                    </p>
                    {person.role !== 'owner' &&
                      (info.role === 'owner' || person.role === 'member') && (
                        <button
                          onClick={() =>
                            void run(
                              'manage',
                              person.subject,
                              person.suspended ? 'restore' : 'suspend'
                            )
                          }
                        >
                          {person.suspended ? 'Restore' : 'Suspend'}
                        </button>
                      )}
                    {info.role === 'owner' && person.role !== 'owner' && (
                      <button
                        onClick={() =>
                          void run(
                            'manage',
                            person.subject,
                            person.role === 'admin' ? 'member' : 'admin'
                          )
                        }
                      >
                        {person.role === 'admin' ? 'Make member' : 'Make admin'}
                      </button>
                    )}
                  </div>
                ))}
              </>
            )}
          </fieldset>
        )}
      </dialog>
    </>
  );
}
