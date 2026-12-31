import { createHash, randomBytes, randomUUID } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { join } from 'node:path';

export const digest = (value: string) => createHash('sha256').update(value).digest('hex');
export const issuer = 'fh-f2-preview';
export type Login = { subject: string; id: string; key: string; role: string };
export type Credential = { subject: string; publicKey: string; counter: number; disabled: number };
export type Pending = {
  action: string;
  challenge: string;
  login: string;
  target: string;
  value: string;
};
export class Denied extends Error {
  status: number;
  constructor(status = 401) {
    super('Access denied');
    this.status = status;
  }
}

export function openRegistry(directory: string) {
  const db = new DatabaseSync(join(directory, 'accounts.sqlite'), { timeout: 2000 });
  try {
    db.exec(`
      PRAGMA foreign_keys=ON;
      CREATE TABLE IF NOT EXISTS accounts(
        subject TEXT PRIMARY KEY, user_id TEXT UNIQUE NOT NULL,
        role TEXT NOT NULL DEFAULT 'member' CHECK(role IN ('owner','admin','member')),
        suspended INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE IF NOT EXISTS credentials(
        key TEXT PRIMARY KEY, subject TEXT NOT NULL REFERENCES accounts(subject),
        publicKey TEXT NOT NULL, counter INTEGER NOT NULL, disabled INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE IF NOT EXISTS logins(
        id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE, subject TEXT NOT NULL REFERENCES accounts(subject),
        key TEXT NOT NULL REFERENCES credentials(key), expires INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS login_owner ON logins(subject);
      CREATE TABLE IF NOT EXISTS codes(digest TEXT PRIMARY KEY, subject TEXT NOT NULL REFERENCES accounts(subject));
      CREATE TABLE IF NOT EXISTS challenges(
        id TEXT PRIMARY KEY, action TEXT, challenge TEXT, login TEXT, target TEXT, value TEXT, expires INTEGER
      );
      CREATE TABLE IF NOT EXISTS setup(id INTEGER PRIMARY KEY CHECK(id=1),digest TEXT,expires INTEGER);
      CREATE TABLE IF NOT EXISTS budgets(scope TEXT PRIMARY KEY, minute INTEGER, used INTEGER);
    `);
    return db;
  } catch (error) {
    db.close();
    throw error;
  }
}

// Keep asynchronous WebAuthn operations outside this short, serialized write.
export function atomic<T>(db: DatabaseSync, work: () => T) {
  db.exec('BEGIN IMMEDIATE');
  try {
    const result = work();
    db.exec('COMMIT');
    return result;
  } catch (error) {
    db.exec('ROLLBACK');
    throw error;
  }
}

export function limit(db: DatabaseSync, scope: string, max: number) {
  // One loopback host. Never derive identity from a browser-supplied forwarding header.
  const used = db
    .prepare(
      `INSERT INTO budgets VALUES (?,unixepoch()/60,1)
    ON CONFLICT(scope) DO UPDATE SET minute=excluded.minute,
    used=CASE WHEN minute=excluded.minute THEN used+1 ELSE 1 END
    RETURNING used`
    )
    .get(scope);
  if (!used || Number(used.used) > max) throw new Denied(429);
}

export function login(db: DatabaseSync, token: string) {
  const row = db
    .prepare(
      `SELECT l.id,l.key,l.subject,a.role FROM logins l JOIN accounts a USING(subject)
    WHERE digest=? AND expires>unixepoch() AND suspended=0`
    )
    .get(digest(token));
  if (!row) throw new Denied();
  return row as Login;
}

export function credential(db: DatabaseSync, key: string) {
  return db.prepare('SELECT * FROM credentials WHERE key=?').get(key) as Credential | undefined;
}

export function addKey(
  db: DatabaseSync,
  key: string,
  subject: string,
  publicKey: string,
  counter: number
) {
  if (key === subject) {
    db.prepare('INSERT INTO accounts(subject,user_id) VALUES(?,?)').run(
      subject,
      digest(JSON.stringify([issuer, subject]))
    );
  }
  db.prepare('INSERT INTO credentials(key,subject,publicKey,counter) VALUES(?,?,?,?)').run(
    key,
    subject,
    publicKey,
    counter
  );
}

export function codeVersion(db: DatabaseSync, subject: string) {
  const row = db.prepare('SELECT MIN(digest) AS first FROM codes WHERE subject=?').get(subject);
  return row?.first ? digest(String(row.first)) : '';
}

export function rotateCodes(db: DatabaseSync, subject: string, expected?: string) {
  if (expected !== undefined && expected !== codeVersion(db, subject)) throw new Denied(409);
  db.prepare('DELETE FROM codes WHERE subject=?').run(subject);
  const add = db.prepare('INSERT INTO codes VALUES(?,?)');
  return Array.from({ length: 6 }, () => {
    const code = randomBytes(20).toString('hex');
    add.run(digest(code), subject);
    return code;
  });
}

export function recoverySubject(db: DatabaseSync, code: string) {
  const account = db
    .prepare(
      `SELECT subject FROM codes JOIN accounts USING(subject)
    WHERE digest=? AND suspended=0`
    )
    .get(digest(code.trim()));
  if (!account) throw new Denied();
  return String(account.subject);
}

export function recover(db: DatabaseSync, code: string) {
  const subject = recoverySubject(db, code);
  db.prepare('DELETE FROM logins WHERE subject=?').run(subject);
  db.prepare('DELETE FROM codes WHERE subject=?').run(subject);
  // Keep tombstones so an old JSON credential cannot be imported again.
  db.prepare('UPDATE credentials SET disabled=1 WHERE subject=?').run(subject);
  return subject;
}

type PeopleRequest = { query?: unknown; cursor?: unknown; limit?: unknown };

export function peoplePage(
  db: DatabaseSync,
  user: Login,
  { query = '', cursor, limit = 20 }: PeopleRequest = {}
) {
  if (user.role !== 'admin' && user.role !== 'owner') throw new Denied(403);
  if (
    typeof query !== 'string' ||
    query.length > 64 ||
    typeof limit !== 'number' ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > 100
  )
    throw new Denied(400);
  const prefix = query.trim().toLowerCase();
  const scope = user.subject + ':' + prefix + ':';
  let after = '';
  if (cursor !== undefined) {
    if (typeof cursor !== 'string' || !cursor.startsWith(scope)) throw new Denied(400);
    after = cursor.slice(scope.length);
    if (!/^[a-f0-9]{64}$/.test(after) || !after.startsWith(prefix)) throw new Denied(400);
  }

  // Subjects are lowercase hex. A prefix range keeps the primary-key index usable.
  if (/[^a-f0-9]/.test(prefix)) return { people: [], nextCursor: null };
  const people = db
    .prepare(
      `SELECT subject,role,suspended FROM accounts
       WHERE subject>=? AND subject<? AND subject<>? AND subject<>? ORDER BY subject LIMIT ?`
    )
    .all(after || prefix, prefix + '\uFFFF', after, user.subject, limit + 1);
  if (people.length > limit) {
    people.pop();
    return { people, nextCursor: scope + people[limit - 1].subject };
  }
  return { people, nextCursor: null };
}

export function accountInfo(db: DatabaseSync, user: Login) {
  const { subject, role } = user;
  return {
    ...user,
    keys: db.prepare('SELECT key FROM credentials WHERE subject=? AND disabled=0').all(subject),
    sessions: db
      .prepare(
        'SELECT id,expires FROM logins WHERE subject=? AND expires>unixepoch() ORDER BY expires DESC'
      )
      .all(subject),
    ...(role === 'member' ? { people: [], nextCursor: null } : peoplePage(db, user)),
    setupAvailable: !!db.prepare('SELECT 1 FROM setup WHERE expires>unixepoch()').get(),
    codeVersion: codeVersion(db, subject),
  };
}

export function manage(db: DatabaseSync, user: Login, target: string, value: string) {
  const person = db.prepare('SELECT role,suspended FROM accounts WHERE subject=?').get(target);
  if (!person || target === user.subject || person.role === 'owner') throw new Denied(403);
  if (value === 'suspend' || value === 'restore') {
    if (user.role !== 'owner' && !(user.role === 'admin' && person.role === 'member'))
      throw new Denied(403);
    if (person.suspended === Number(value === 'suspend')) return;
    db.prepare('UPDATE accounts SET suspended=? WHERE subject=?').run(
      Number(value === 'suspend'),
      target
    );
  } else {
    if (user.role !== 'owner' || !['member', 'admin'].includes(value)) throw new Denied(403);
    if (person.role === value) return;
    db.prepare('UPDATE accounts SET role=? WHERE subject=?').run(value, target);
  }
  db.prepare('DELETE FROM logins WHERE subject=?').run(target);
}

export function startChallenge(db: DatabaseSync, pending: Pending) {
  const id = randomUUID();
  db.prepare('DELETE FROM challenges WHERE expires<=unixepoch()').run();
  db.prepare('DELETE FROM logins WHERE expires<=unixepoch()').run();
  if (Number(db.prepare('SELECT COUNT(*) AS n FROM challenges').get()?.n) >= 256)
    throw new Denied(429);
  db.prepare('INSERT INTO challenges VALUES(?,?,?,?,?,?,unixepoch()+180)').run(
    id,
    pending.action,
    pending.challenge,
    pending.login,
    pending.target,
    pending.value
  );
  return id;
}

export function takeChallenge(db: DatabaseSync, id: string) {
  const row = db
    .prepare('DELETE FROM challenges WHERE id=? AND expires>unixepoch() RETURNING *')
    .get(id);
  if (!row) throw new Denied();
  return row as Pending;
}

export function setupCode(db: DatabaseSync) {
  return atomic(db, () => {
    if (db.prepare("SELECT 1 FROM accounts WHERE role='owner'").get()) throw new Denied(403);
    const code = randomBytes(24).toString('hex');
    db.prepare('INSERT OR REPLACE INTO setup VALUES(1,?,unixepoch()+600)').run(digest(code));
    return code;
  });
}

export function claimOwner(db: DatabaseSync, user: Login, code: string) {
  if (
    db.prepare("SELECT 1 FROM accounts WHERE role='owner'").get() ||
    !db.prepare('DELETE FROM setup WHERE digest=? AND expires>unixepoch()').run(digest(code.trim()))
      .changes
  )
    throw new Denied(403);
  db.prepare("UPDATE accounts SET role='owner' WHERE subject=?").run(user.subject);
  db.prepare('DELETE FROM logins WHERE subject=? AND id<>?').run(user.subject, user.id);
}
