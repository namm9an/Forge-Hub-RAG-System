import { NextRequest, NextResponse } from 'next/server';
import { createHash, randomUUID, sign } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import {
  generateRegistrationOptions,
  generateAuthenticationOptions,
  verifyAuthenticationResponse,
  verifyRegistrationResponse,
} from '@simplewebauthn/server';

const origin = 'http://localhost:3000';
const rpID = 'localhost';
const challenges = new Map<string, { value: string; register: boolean; expires: number }>();
const headers = { 'Cache-Control': 'no-store' };
const fail = (status = 401) =>
  NextResponse.json({ error: 'Passkey verification unavailable' }, { status, headers });
const encode = (data: object) => Buffer.from(JSON.stringify(data)).toString('base64url');

// The optional local issuer is confined to the loopback preview. FastAPI verifies its RS256 signature.
export async function POST(request: NextRequest) {
  const directory = process.env.FORGE_PASSKEY_DIR;
  if (
    !directory ||
    request.headers.get('origin') !== origin ||
    request.headers.get('host') !== 'localhost:3000'
  )
    return fail(403);
  if (
    request.headers.get('content-type') !== 'application/json' ||
    Number(request.headers.get('content-length')) > 65536
  )
    return fail(400);
  try {
    const body = await request.json();
    const now = Date.now();
    for (const [id, entry] of challenges) if (entry.expires < now) challenges.delete(id);
    if (body.action === 'register' || body.action === 'login') {
      if (challenges.size >= 256) return fail(429);
      const register = body.action === 'register';
      const options = register
        ? await generateRegistrationOptions({
            rpID,
            rpName: 'Forge Hub',
            userName: 'Reader ' + randomUUID().slice(0, 8),
            authenticatorSelection: { residentKey: 'required', userVerification: 'required' },
          })
        : await generateAuthenticationOptions({ rpID, userVerification: 'required' });
      const id = randomUUID();
      challenges.set(id, { register, value: options.challenge, expires: now + 180000 });
      const reply = NextResponse.json(options, { headers });
      reply.cookies.set('fh_challenge', id, {
        httpOnly: true,
        sameSite: 'strict',
        path: '/api/passkey',
        maxAge: 180,
      });
      return reply;
    }
    const id = request.cookies.get('fh_challenge')?.value;
    if (!id || body.action !== 'verify') return fail();
    const pending = challenges.get(id);
    challenges.delete(id);
    if (!pending) return fail();
    const response = body.response;
    const expected = {
      expectedOrigin: origin,
      expectedRPID: rpID,
      expectedChallenge: pending.value,
      requireUserVerification: true,
    };
    const key = await readFile(join(directory, 'issuer.pem'));
    const subject = createHash('sha256').update(response.id).digest('hex');
    const file = join(directory, subject + '.json');
    if (pending.register) {
      const { verified, registrationInfo } = await verifyRegistrationResponse({
        ...expected,
        response,
      });
      if (!verified || !registrationInfo || registrationInfo.credential.id !== response.id)
        return fail();
      const { publicKey, counter } = registrationInfo.credential;
      await writeFile(
        file,
        JSON.stringify({ publicKey: Buffer.from(publicKey).toString('base64url'), counter }),
        { flag: 'wx', mode: 0o600 }
      );
    } else {
      const record = JSON.parse(await readFile(file, 'utf8'));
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
      if (authenticationInfo.newCounter !== record.counter)
        await writeFile(
          file,
          JSON.stringify({ ...record, counter: authenticationInfo.newCounter })
        );
    }
    const iat = Math.floor(Date.now() / 1000);
    const message =
      encode({ alg: 'RS256', typ: 'JWT' }) +
      '.' +
      encode({ iss: 'fh-f2-preview', aud: 'fh-local', sub: subject, iat, exp: iat + 3600 });
    const token =
      message + '.' + sign('RSA-SHA256', Buffer.from(message), key).toString('base64url');
    const reply = NextResponse.json({ token, subject }, { headers });
    reply.cookies.set('fh_challenge', '', {
      httpOnly: true,
      sameSite: 'strict',
      path: '/api/passkey',
      maxAge: 0,
    });
    return reply;
  } catch {
    return fail();
  }
}
