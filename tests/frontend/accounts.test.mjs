import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  accountInfo,
  addKey,
  atomic,
  credential,
  Denied,
  digest,
  limit,
  login,
  manage,
  openRegistry,
  recover,
  rotateCodes,
  startChallenge,
  takeChallenge,
} from '../../apps/frontend/lib/accounts.ts';

function setup(t) {
  const path = mkdtempSync(join(tmpdir(), 'forge-registry-'));
  const db = openRegistry(path),
    other = openRegistry(path);
  t.after(() => {
    db.close();
    other.close();
    rmSync(path, { recursive: true, force: true });
  });
  for (const subject of ['owner', 'admin', 'member', 'other']) {
    addKey(db, subject, subject, 'test', 0);
    if (subject === 'admin' || subject === 'owner')
      db.prepare('UPDATE accounts SET role=? WHERE subject=?').run(subject, subject);
    db.prepare('INSERT INTO logins VALUES(?,?,?,?,unixepoch()+3600)').run(
      subject,
      digest(subject),
      subject,
      subject
    );
  }
  return { db, other };
}
test('one-time challenges and throttling are shared across worker connections', (t) => {
  const { db, other } = setup(t);
  for (let i = 0; i < 12; i++) limit(i % 2 ? db : other, 'login', 12);
  assert.throws(
    () => limit(other, 'login', 12),
    (e) => e.status === 429
  );
  db.prepare('UPDATE budgets SET minute=minute-1').run();
  limit(other, 'login', 12);
  const pending = { action: 'login', challenge: 'value', login: '', target: '', value: '' };
  const id = startChallenge(db, pending);
  assert.equal(takeChallenge(other, id).challenge, 'value');
  assert.throws(() => takeChallenge(db, id), Denied);
  const expired = startChallenge(db, pending);
  db.exec('UPDATE challenges SET expires=unixepoch()');
  assert.throws(() => takeChallenge(other, expired), Denied);
});
test('failed recovery rolls back and successful recovery consumes every old credential', (t) => {
  const { db, other } = setup(t);
  addKey(db, 'backup', 'member', 'test', 0);
  const old = rotateCodes(db, 'member');
  const codes = rotateCodes(db, 'member');
  assert.throws(() => recover(db, old[0]), Denied);
  assert.throws(
    () =>
      atomic(db, () => {
        recover(db, codes[0]);
        throw Error('signing failure');
      }),
    /signing failure/
  );
  assert.equal(login(other, 'member').role, 'member');
  assert.equal(credential(other, 'backup').disabled, 0);
  atomic(db, () => addKey(db, 'new', recover(db, codes[0]), 'test', 0));
  assert.equal(credential(other, 'new').subject, 'member');
  assert.throws(() => login(other, 'member'), Denied);
  for (const key of ['backup', 'member']) assert.equal(credential(other, key).disabled, 1);
  for (const code of codes) assert.throws(() => recover(other, code), Denied);
  assert.equal(login(other, 'other').subject, 'other');
});
test('only the owner changes roles, admins can only suspend ordinary members', (t) => {
  const { db, other } = setup(t);
  const user = login(db, 'member'),
    admin = login(db, 'admin'),
    owner = login(db, 'owner');
  assert.deepEqual(accountInfo(db, user).people, []);
  for (const [actor, target, value] of [
    [user, 'other', 'suspend'],
    [admin, 'owner', 'suspend'],
    [admin, 'other', 'admin'],
    [owner, 'owner', 'member'],
    [admin, 'admin', 'restore'],
    [owner, 'other', 'owner'],
  ])
    assert.throws(() => manage(db, actor, target, value), Denied);
  const codes = rotateCodes(db, 'other');
  manage(db, admin, 'other', 'suspend');
  assert.throws(() => login(other, 'other'), Denied);
  assert.throws(() => recover(other, codes[0]), Denied);
  manage(db, admin, 'other', 'restore');
  assert.throws(() => login(other, 'other'), Denied);
  manage(db, owner, 'member', 'admin');
  assert.throws(() => login(other, 'member'), Denied);
  assert.throws(() => manage(db, admin, 'member', 'suspend'), Denied);
  assert.equal(accountInfo(db, owner).people.find((p) => p.subject === 'member').role, 'admin');
});

import { claimOwner, setupCode } from '../../apps/frontend/lib/accounts.ts';

test('ownership requires a current operator grant and can only be bootstrapped once', (t) => {
  const { db, other } = setup(t);
  db.exec("UPDATE accounts SET role='member'");
  const user = login(db, 'member');
  assert.equal(user.role, 'member');
  const stale = setupCode(db);
  db.exec('UPDATE setup SET expires=unixepoch()');
  assert.throws(() => atomic(db, () => claimOwner(db, user, stale)), Denied);
  const overwritten = setupCode(db),
    fresh = setupCode(other);
  assert.throws(() => atomic(db, () => claimOwner(db, user, overwritten)), Denied);
  atomic(other, () => claimOwner(other, user, fresh));
  assert.equal(login(db, 'member').role, 'owner');
  assert.throws(() => atomic(db, () => claimOwner(db, login(db, 'other'), fresh)), Denied);
  assert.throws(() => setupCode(other), Denied);
});
