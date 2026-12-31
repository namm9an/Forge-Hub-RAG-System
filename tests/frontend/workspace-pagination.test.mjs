import { test } from 'node:test';
import assert from 'node:assert/strict';
import { workspaceApi } from '../../apps/frontend/lib/workspace.ts';

test('history pages retain the boundary, oldest first within each page', async (t) => {
  const rows = ['new', 'old'].map((id) => ({ id, user_message: id, assistant_message: id }));
  t.mock.method(globalThis, 'fetch', async (url) => {
    const params = new URL(url).searchParams;
    assert.equal(params.get('limit'), '20');
    assert.equal(params.get('session_id'), 'owner-scope');
    assert.equal(params.get('cursor'), 'time+01:30/key');
    return Response.json({ messages: rows, next_cursor: 'next' });
  });
  const api = workspaceApi('local', new AbortController().signal);
  const page = await api.history('owner-scope', 'time+01:30/key');
  assert.equal(page.next, 'next');
  assert.deepEqual(
    page.items.map((item) => item.id),
    ['old', 'new']
  );
});

test('document paging passes the server cursor unchanged and stops at the final page', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url) => {
    const params = new URL(url).searchParams;
    assert.equal(params.get('cursor'), 'document/key+time');
    assert.equal(params.get('limit'), '3');
    return Response.json({ documents: [{ id: 'end' }] });
  });
  const api = workspaceApi('local', new AbortController().signal);
  const page = await api.documents('owner-scope', 'document/key+time');
  assert.deepEqual(page, { items: [{ id: 'end' }], next: null });
});

test('a repeated cursor stops document and history pagination', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ next_cursor: 'unchanged' }));
  const api = workspaceApi('local', new AbortController().signal);
  await assert.rejects(api.documents('owner', 'unchanged'), /Page did not advance/);
  await assert.rejects(api.history('owner', 'unchanged'), /Page did not advance/);
});

test('a completed stream identifies the saved turn even for a repeated question', async (t) => {
  let next = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    const complete = JSON.stringify({ complete: true, sources: [], turn_id: String(++next) });
    return new Response(
      'event: message\ndata: {"token":"Answer"}\n\nevent: complete\ndata: ' + complete + '\n\n',
      { headers: { 'Content-Type': 'text/event-stream' } }
    );
  });
  const api = workspaceApi('local', new AbortController().signal);
  const ask = () => api.ask('owner', 'Same question', () => {});
  assert.equal((await ask()).turnId, '1');
  assert.equal((await ask()).turnId, '2');
});
