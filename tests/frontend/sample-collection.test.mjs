import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { openSample } from '../../apps/frontend/lib/workspace.ts';

function sample(t, id = 'trial') {
  const calls = [];
  const signal = new AbortController().signal;
  const docs = ['search-guide.pdf', 'citation-guide.pdf'].map((filename, i) => ({
    id: 'guide-' + i,
    filename,
  }));
  t.mock.method(globalThis, 'fetch', async (path) => {
    const data = await readFile(new URL('../../apps/frontend/public' + path, import.meta.url));
    return new Response(data);
  });
  const api = {
    create: async () => id,
    upload: async (key, files) => {
      calls.push(['upload', key]);
      return new Map(files.map((file, i) => [docs[i].id, file]));
    },
    list: async () => docs,
    reset: async (key) => calls.push(['reset', key]),
  };
  return { calls, api, start: () => openSample(api, 'personal', signal) };
}
test('both published sample guides are actual PDFs mapped to the isolated session', async (t) => {
  const { calls, start } = sample(t);
  const result = await start();
  assert.deepEqual(calls, [['upload', 'trial']]);
  assert.deepEqual(
    [...result.originals.values()].map((f) => f.name),
    ['search-guide.pdf', 'citation-guide.pdf']
  );
  assert.equal(result.id, 'trial');
});
test('a reused personal session cannot receive or lose files during sample setup', async (t) => {
  const { calls, start } = sample(t, 'personal');
  await assert.rejects(start, /session unavailable/);
  assert.deepEqual(calls, []);
});
test('a missing guide rolls back only the new sample session', async (t) => {
  const { api, calls, start } = sample(t);
  api.list = async () => [];
  await assert.rejects(start, /Incomplete sample/);
  assert.deepEqual(calls, [
    ['upload', 'trial'],
    ['reset', 'trial'],
  ]);
});
