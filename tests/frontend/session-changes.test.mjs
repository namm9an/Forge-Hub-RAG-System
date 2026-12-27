import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  accountInfo,
  addKey,
  atomic,
  Denied,
  digest,
  login,
  manage,
  openRegistry,
  recover,
  rotateCodes,
} from '../../apps/frontend/lib/accounts.ts';

function registry(t) {
  const path = mkdtempSync(join(tmpdir(), 'account-changes-'));
  const db = openRegistry(path);
  t.after(() => {
    db.close();
    rmSync(path, { recursive: true, force: true });
  });
  addKey(db, 'reader', 'reader', 'public', 0);
  return db;
}

test('a repeated access decision preserves sessions issued after the transition', (t) => {
  const db = registry(t);
  const owner = { role: 'owner', subject: 'owner' };
  const change = (value) => atomic(db, () => manage(db, owner, 'reader', value));
  change('suspend');
  for (const action of ['restore', 'admin', 'member']) {
    change(action);
    db.prepare("INSERT INTO logins VALUES(?,?,'reader','reader',unixepoch()+3600)").run(
      action,
      digest(action)
    );
    change(action);
    assert.equal(login(db, action).subject, 'reader');
    assert.throws(() => manage(db, { role: 'member' }, 'reader', action), Denied);
    assert.equal(db.prepare('SELECT COUNT(*) n FROM logins').get().n, 1);
  }
});

test('only the recovery batch explicitly confirmed by the caller can be replaced', (t) => {
  const db = registry(t);
  const version = () => accountInfo(db, { subject: 'reader', role: 'member' }).codeVersion;
  const issue = (expected) => atomic(db, () => rotateCodes(db, 'reader', expected));
  const first = issue('');
  assert.throws(() => issue(''), Denied);
  const original = version();
  assert.ok(original);
  const second = issue(original);
  assert.notEqual(version(), original);
  assert.throws(() => issue(original), Denied);
  assert.throws(() => recover(db, first[0]), Denied);
  assert.equal(db.prepare('SELECT COUNT(*) n FROM codes').get().n, 6);
  assert.equal(
    atomic(db, () => recover(db, second[0])),
    'reader'
  );
});
