import { startRegistration, startAuthentication } from '@simplewebauthn/browser';

export async function exchange(action: string, token = '', data: object = {}) {
  const res = await fetch('/api/passkey', {
    method: 'POST',
    cache: 'no-store',
    redirect: 'error',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: 'Bearer ' + token } : {}),
    },
    body: JSON.stringify({ action, ...data }),
  });
  if (res.status === 429)
    throw new Error('Too many attempts. Wait one minute before trying again.');
  if (!res.ok)
    throw new Error('Could not verify this request. Check your passkey or recovery code.');
  return res.json();
}

export async function authenticate(
  action: 'login' | 'register' | 'recover',
  code = ''
): Promise<{ token: string; subject: string; keyId: string }> {
  if (action === 'recover' && !/^[a-f0-9]{40}$/.test(code))
    throw new Error('Enter the full 40-character recovery code.');
  const optionsJSON = await exchange(action, '', { code });
  const response =
    action === 'login'
      ? await startAuthentication({ optionsJSON })
      : await startRegistration({ optionsJSON });
  const result = await exchange('verify', '', { response, code, challenge: optionsJSON.challenge });
  return { ...result, keyId: response.id };
}

export async function confirmChange(
  token: string,
  keyId: string,
  action: string,
  target = '',
  value = '',
  code = ''
) {
  const optionsJSON = await exchange(action, token, { target, value });
  optionsJSON.allowCredentials = [{ type: 'public-key', id: keyId }];
  const response = await startAuthentication({ optionsJSON });
  const result = await exchange('verify', token, {
    response,
    code,
    challenge: optionsJSON.challenge,
  });
  if (action !== 'backup') return result;
  const backup = await startRegistration({ optionsJSON: result });
  return exchange('verify', token, { response: backup, challenge: result.challenge });
}
