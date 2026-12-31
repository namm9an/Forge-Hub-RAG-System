import { test } from 'node:test';
import assert from 'node:assert/strict';
import { workspaceApi } from '../../apps/frontend/lib/workspace.ts';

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
