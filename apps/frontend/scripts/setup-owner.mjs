import { openRegistry, setupCode } from '../lib/accounts.ts';

const directory = process.env.FORGE_PASSKEY_DIR;
if (!directory) throw Error('Set FORGE_PASSKEY_DIR to the private issuer directory.');
const db = openRegistry(directory);
try {
  console.log('Redeem in Account within 10 minutes. Keep this one-time code private.');
  console.log(setupCode(db));
} finally {
  db.close();
}
