import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { NextRequest } from 'next/server.js';
import { openRegistry, addKey, rotateCodes } from '../../apps/frontend/lib/accounts.ts';

// Resolve the app's TypeScript alias and Next's extensionless import under Node.
const hooks = registerHooks({
  resolve(name, context, next) {
    if (name === '@/lib/accounts')
      return next(new URL('../../apps/frontend/lib/accounts.ts', import.meta.url).href, context);
    return next(name === 'next/server' ? 'next/server.js' : name, context);
  },
});
const { POST } = await import('../../apps/frontend/app/api/passkey/route.ts');
hooks.deregister();

function setup(t) {
  const dir = mkdtempSync(join(tmpdir(), 'forge-passkeys-'));
  const saved = process.env.FORGE_PASSKEY_DIR;
  process.env.FORGE_PASSKEY_DIR = dir;
  const db = openRegistry(dir);
  t.after(() => {
    if (saved === undefined) delete process.env.FORGE_PASSKEY_DIR;
    else process.env.FORGE_PASSKEY_DIR = saved;
    db.close();
    rmSync(dir, { recursive: true, force: true });
  });
  return db;
}

function begin(action, code) {
  const origin = 'http://localhost:3000';
  const body = JSON.stringify({ action, code });
  return POST(
    new NextRequest(origin + '/api/passkey', {
      method: 'POST',
      body,
      headers: {
        host: 'localhost:3000',
        origin,
        'content-type': 'application/json',
        'content-length': String(Buffer.byteLength(body)),
      },
    })
  );
}

test('concurrent passkey prompts retain separate browser bindings', async (t) => {
  setup(t);
  const replies = await Promise.all(
    ['register', 'register', 'login'].map((action) => begin(action))
  );
  const bindings = replies.map((reply) => {
    assert.equal(reply.status, 200);
    const [cookie] = reply.cookies.getAll();
    assert.equal(cookie.httpOnly, true);
    return cookie.name;
  });
  assert.equal(new Set(bindings).size, replies.length);
});

test('only a current code for an active account can open recovery without spending it', async (t) => {
  const db = setup(t);
  addKey(db, 'member', 'member', 'public', 0);
  const [old] = rotateCodes(db, 'member');
  const [current] = rotateCodes(db, 'member');
  assert.equal((await begin('recover', old)).status, 401);
  assert.equal((await begin('recover', current)).status, 200);
  assert.equal((await begin('recover', current)).status, 200);
  db.exec('UPDATE accounts SET suspended=1');
  assert.equal((await begin('recover', current)).status, 401);
  assert.equal(db.prepare('SELECT COUNT(*) n FROM codes').get().n, 6);
  assert.equal(db.prepare('SELECT disabled FROM credentials').get().disabled, 0);
});
