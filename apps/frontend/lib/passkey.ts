import { startRegistration, startAuthentication } from '@simplewebauthn/browser';

async function exchange(action: string, response?: unknown) {
  const res = await fetch('/api/passkey', {
    method: 'POST',
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, response }),
  });
  if (!res.ok) throw new Error('Passkey unavailable');
  return res.json();
}
export async function authenticate(register: boolean): Promise<{ token: string; subject: string }> {
  const optionsJSON = await exchange(register ? 'register' : 'login');
  const response = register
    ? await startRegistration({ optionsJSON })
    : await startAuthentication({ optionsJSON });
  return exchange('verify', response);
}
