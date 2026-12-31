import { NextRequest, NextResponse } from 'next/server';
import { randomUUID, sign } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import {
  generateRegistrationOptions,
  generateAuthenticationOptions,
  verifyAuthenticationResponse,
  verifyRegistrationResponse,
} from '@simplewebauthn/server';
import {
  accountInfo,
  addKey,
  atomic,
  claimOwner,
  codeVersion,
  credential,
  Denied,
  digest,
  issuer,
  limit,
  login,
  manage,
  openRegistry,
  peoplePage,
  recover,
  recoverySubject,
  rotateCodes,
  startChallenge,
  takeChallenge,
} from '@/lib/accounts';

const origin = 'http://localhost:3000';
const rpID = 'localhost';
const headers = { 'Cache-Control': 'no-store' };
const encode = (data: object) => Buffer.from(JSON.stringify(data)).toString('base64url');
const cookie = { httpOnly: true, sameSite: 'strict' as const, path: '/api/passkey' };
const cookieName = (challenge: string) => 'fh_challenge_' + digest(challenge);

export async function POST(request: NextRequest) {
  let consumed = '';
  const json = (data: object = {}, status = 200) => {
    const reply = NextResponse.json(data, {
      status,
      headers: status === 429 ? { ...headers, 'Retry-After': '60' } : headers,
    });
    if (consumed) reply.cookies.set(consumed, '', { ...cookie, maxAge: 0 });
    return reply;
  };
  const fail = (status = 401) => json({ error: 'Passkey verification unavailable' }, status);
  const directory = process.env.FORGE_PASSKEY_DIR;
  if (
    !directory ||
    request.headers.get('origin') !== origin ||
    request.headers.get('host') !== 'localhost:3000'
  )
    return fail(403);
  const size = Number(request.headers.get('content-length'));
  if (
    request.headers.get('content-type') !== 'application/json' ||
    !Number.isInteger(size) ||
    size < 2 ||
    size > 65536
  )
    return fail(400);
  let db: ReturnType<typeof openRegistry> | undefined;
  try {
    const registry = openRegistry(directory);
    db = registry;
    const {
      action,
      response,
      target = '',
      value = '',
      code = '',
      challenge = '',
      query,
      cursor,
      limit: pageSize,
    } = await request.json();
    // Keep sign-out available even when the sign-in budget is exhausted.
    const revoking = ['logout', 'revoke', 'logoutAll'].includes(action);
    limit(registry, revoking ? 'revocations' : 'loopback', 60);
    if (
      [action, target, value, code, challenge].some((x) => typeof x !== 'string' || x.length > 100)
    )
      return fail(400);
    const token = request.headers.get('authorization')?.match(/^Bearer ([^ ]+)$/)?.[1] ?? '';
    const current = () => login(registry, token);
    const begin = async (mode: string, session = '', person = '', change = '') => {
      const options = ['register', 'recover', 'attach'].includes(mode)
        ? await generateRegistrationOptions({
            rpID,
            rpName: 'Forge Hub',
            userName: 'Reader ' + randomUUID().slice(0, 8),
            authenticatorSelection: { residentKey: 'required', userVerification: 'required' },
          })
        : await generateAuthenticationOptions({ rpID, userVerification: 'required' });
      const id = atomic(registry, () =>
        startChallenge(registry, {
          action: mode,
          challenge: options.challenge,
          login: session,
          target: person,
          value: change,
        })
      );
      const reply = json(options);
      reply.cookies.set(cookieName(options.challenge), id, { ...cookie, maxAge: 180 });
      return reply;
    };
    if (action === 'info') return json(atomic(registry, () => accountInfo(registry, current())));
    if (action === 'people')
      return json(
        atomic(registry, () => peoplePage(registry, current(), { query, cursor, limit: pageSize }))
      );
    if (revoking) {
      atomic(registry, () => {
        const user = current();
        if (action === 'logoutAll')
          registry.prepare('DELETE FROM logins WHERE subject=?').run(user.subject);
        else
          registry
            .prepare('DELETE FROM logins WHERE subject=? AND id=?')
            .run(user.subject, action === 'logout' ? user.id : target);
      });
      return json();
    }
    if (['register', 'recover', 'login'].includes(action)) {
      limit(registry, action, action === 'login' ? 12 : 5);
      if (action === 'recover') {
        recoverySubject(registry, code);
        return await begin(action, '', '', digest(code));
      }
      return await begin(action);
    }
    if (['backup', 'codes', 'remove', 'manage', 'owner'].includes(action)) {
      return await begin(action, current().id, target, value);
    }
    if (action !== 'verify') return fail(400);
    consumed = cookieName(challenge);
    const pending = takeChallenge(registry, request.cookies.get(consumed)?.value ?? '');
    const mode = pending.action;
    if (pending.challenge !== challenge || (mode === 'recover' && pending.value !== digest(code)))
      return fail();
    if (!response || typeof response.id !== 'string' || !response.id) return fail();
    const expected = {
      expectedOrigin: origin,
      expectedRPID: rpID,
      expectedChallenge: pending.challenge,
      requireUserVerification: true,
    };
    const key = digest(response.id);
    const file = join(directory, key + '.json');
    const legacy = async () => {
      try {
        return JSON.parse(await readFile(file, 'utf8'));
      } catch (e) {
        if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e;
      }
    };
    const pem = await readFile(join(directory, 'issuer.pem'));
    const issue = (subject: string) => {
      const iat = Math.floor(Date.now() / 1000),
        id = randomUUID(),
        exp = iat + 3600;
      const message =
        encode({ alg: 'RS256', typ: 'JWT' }) +
        '.' +
        encode({ iss: issuer, aud: 'fh-local', sub: subject, iat, exp, jti: id });
      const signed =
        message + '.' + sign('RSA-SHA256', Buffer.from(message), pem).toString('base64url');
      registry
        .prepare('INSERT INTO logins VALUES(?,?,?,?,?)')
        .run(id, digest(signed), subject, key, exp);
      return json({ token: signed, subject });
    };
    const bound = () => {
      const user = current();
      if (user.id !== pending.login) throw new Denied();
      return user;
    };
    if (['register', 'recover', 'attach'].includes(mode)) {
      if (credential(registry, key) || (await legacy())) return fail();
      const { verified, registrationInfo } = await verifyRegistrationResponse({
        ...expected,
        response,
      });
      if (!verified || registrationInfo?.credential.id !== response.id) return fail();
      const { publicKey, counter } = registrationInfo.credential;
      return atomic(registry, () => {
        const subject =
          mode === 'recover' ? recover(registry, code) : mode === 'attach' ? bound().subject : key;
        addKey(registry, key, subject, Buffer.from(publicKey).toString('base64url'), counter);
        return mode === 'attach' ? json() : issue(subject);
      });
    }
    const stored = credential(registry, key);
    const record = stored ?? (await legacy());
    if (!record || record.disabled) return fail();
    const { verified, authenticationInfo } = await verifyAuthenticationResponse({
      ...expected,
      response,
      credential: {
        id: response.id,
        publicKey: new Uint8Array(Buffer.from(record.publicKey, 'base64url')),
        counter: record.counter,
      },
    });
    if (!verified) return fail();
    const subject = stored?.subject ?? key;
    const reply = atomic(registry, () => {
      if (!stored) addKey(registry, key, key, record.publicKey, record.counter);
      const updated = registry
        .prepare('UPDATE credentials SET counter=? WHERE key=? AND counter=? AND disabled=0')
        .run(authenticationInfo.newCounter, key, record.counter);
      if (
        !updated.changes ||
        !registry.prepare('SELECT 1 FROM accounts WHERE subject=? AND suspended=0').get(subject)
      )
        throw new Denied();
      if (mode === 'login') return issue(subject);
      const user = bound();
      if (subject !== user.subject || key !== user.key) throw new Denied();
      if (mode === 'backup') return null;
      if (mode === 'codes') {
        const codes = rotateCodes(registry, subject, pending.value);
        return json({ codes, codeVersion: codeVersion(registry, subject) });
      }
      if (mode === 'owner') claimOwner(registry, user, code);
      else if (mode === 'remove') {
        if (user.key === pending.target) throw new Denied(403);
        registry
          .prepare('UPDATE credentials SET disabled=1 WHERE subject=? AND key=?')
          .run(subject, pending.target);
        registry
          .prepare('DELETE FROM logins WHERE subject=? AND key=?')
          .run(subject, pending.target);
      } else if (mode === 'manage') manage(registry, user, pending.target, pending.value);
      else throw new Denied(403);
      return json();
    });
    return reply ?? (await begin('attach', pending.login));
  } catch (error) {
    return fail(error instanceof Denied ? error.status : 401);
  } finally {
    db?.close();
  }
}
