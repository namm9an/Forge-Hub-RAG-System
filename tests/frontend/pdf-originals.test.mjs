import test from 'node:test';
import assert from 'node:assert/strict';
import { workspaceApi } from '../../apps/frontend/lib/workspace.ts';

const api = () => workspaceApi('test-only', new AbortController().signal);
const files = ['first', 'second'].map((text) => new File([text], 'report.pdf'));

test('same-name PDFs stay attached to the returned document IDs in upload order', async (t) => {
  t.mock.method(globalThis, 'fetch', async () =>
    Response.json({
      session_id: 'study',
      documents: ['d1', 'd2'].map((document_id) => ({ document_id, filename: 'report.pdf' })),
    })
  );
  const links = await api().upload('study', files);
  assert.equal(links.get('d2'), files[1]);
  assert.equal(links.get('d1'), files[0]);
  assert.equal(links.has('report.pdf'), false);
});

test('a different session, missing file or wrong filename cannot create an original link', async (t) => {
  const doc = { document_id: 'x', filename: 'report.pdf' };
  const replies = [
    { session_id: 'other', documents: [doc] },
    { session_id: 'study', documents: [] },
    { session_id: 'study', documents: [{ ...doc, filename: 'other.pdf' }] },
  ];
  t.mock.method(globalThis, 'fetch', async () => Response.json(replies.shift()));
  while (replies.length) assert.equal((await api().upload('study', [files[0]])).size, 0);
});

test('upload pressure and timeouts explain how to retry', async (t) => {
  let detail = 'PDF workers are busy';
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail }, { status: 503 }));
  await assert.rejects(api().upload('study', files), /busy/);
  detail = 'PDF processing timed out';
  await assert.rejects(api().upload('study', files), /60 seconds/);
});
