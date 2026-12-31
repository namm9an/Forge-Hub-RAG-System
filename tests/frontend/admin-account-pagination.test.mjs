import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import * as accounts from '../../apps/frontend/lib/accounts.ts';

test('account management bounds the first page and searches across pages by ID prefix', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'forge-people-'));
  const db = accounts.openRegistry(dir);
  t.after(() => {
    db.close();
    rmSync(dir, { recursive: true, force: true });
  });
  const insert = db.prepare('INSERT INTO accounts(subject,user_id) VALUES(?,?)');
  const ids = Array.from({ length: 23 }, (_, i) => i.toString(16).padStart(2, '0').padEnd(64, '0'));
  for (const id of [...ids].reverse()) insert.run(id, id);
  const admin = { subject: ids[1], role: 'admin' };
  const eligible = ids.filter((id) => id !== admin.subject);
  const first = accounts.accountInfo(db, admin);
  assert.deepEqual(
    first.people.map((row) => row.subject),
    eligible.slice(0, 20)
  );
  const last = accounts.peoplePage(db, admin, { cursor: first.nextCursor });
  assert.deepEqual(
    last.people.map((row) => row.subject),
    eligible.slice(20)
  );
  assert.equal(last.nextCursor, null);
  const match = accounts.peoplePage(db, admin, { query: ' 0A ' });
  assert.deepEqual(
    match.people.map((row) => row.subject),
    [ids[10]]
  );
  assert.deepEqual(accounts.peoplePage(db, admin, { query: ids[10] }).people, match.people);
  assert.deepEqual(accounts.peoplePage(db, admin, { query: '%' }).people, []);
  for (const options of [{ cursor: 'invalid' }, { limit: -1 }, { limit: 101 }, { query: [] }])
    assert.throws(() => accounts.peoplePage(db, admin, options), { status: 400 });
  assert.throws(() => accounts.peoplePage(db, { ...admin, role: 'member' }, {}), { status: 403 });
  const matches = ['ab1', 'ab2'].map((value) => value.padEnd(64, '0'));
  for (const id of matches) insert.run(id, id);
  const { nextCursor: cursor } = accounts.peoplePage(db, admin, { query: ' AB ', limit: 1 });
  const continued = accounts.peoplePage(db, admin, { cursor, query: 'ab' });
  assert.deepEqual(
    continued.people.map((row) => row.subject),
    matches.slice(1)
  );
  for (const query of ['a', '', undefined])
    assert.throws(() => accounts.peoplePage(db, admin, { cursor, query }), { status: 400 });
  const other = { ...admin, subject: ids[2] };
  assert.throws(() => accounts.peoplePage(db, other, { cursor, query: 'ab' }), { status: 400 });
  assert.throws(() => accounts.peoplePage(db, other, { cursor: first.nextCursor }), {
    status: 400,
  });
});
