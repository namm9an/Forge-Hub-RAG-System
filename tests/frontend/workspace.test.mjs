import test from 'node:test';
import assert from 'node:assert/strict';
import {
  readAnswer,
  citations,
  request,
  historyTurns,
  workspaceApi,
} from '../../apps/frontend/lib/workspace.ts';

const source = {
  id: 'a',
  document_id: 'd1',
  filename: 'Manual.pdf',
  page_number: 3,
  content: 'A page',
};
const tag = '[Doc: Manual.pdf, Page: 3, Chunk: a]';
const meta = 'event: metadata\ndata: ' + JSON.stringify({ sources: [source] }) + '\n\n';
const terminal = (sources, refusal = false) =>
  'event: complete\ndata: ' +
  JSON.stringify({ complete: true, sources, refusal }) +
  '\n\ndata: [DONE]\n\n';
function stream(text) {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(c) {
      for (const byte of bytes) c.enqueue(Uint8Array.of(byte));
      c.close();
    },
  });
}
test('one byte at a time, multibyte Unicode and CRLF, only terminal evidence', async () => {
  let visible = '';
  const result = await readAnswer(
    stream((meta + 'data: {"token":"हैलो"}\n\n' + terminal([], true)).replaceAll('\n', '\r\n')),
    (text) => (visible = text)
  );
  assert.equal(visible, 'हैलो');
  assert.deepEqual(result.sources, []);
  assert.equal(result.refusal, true);
});
test('early EOF, error, malformed data or DONE alone leave no completed answer', async () => {
  for (const event of [
    '',
    'data: [DONE]\n\n',
    'event: error\ndata: {"error":{}}\n\n',
    'data: {\n\n',
    'event: complete\ndata: {"complete":true}',
  ]) {
    await assert.rejects(
      readAnswer(stream(meta + 'data: {"token":"partial"}\n\n' + event), () => {})
    );
  }
});
test('newest first history preserves repeated questions as separate turns', () => {
  const items = [2, 1].map((i) => ({
    id: String(i),
    user_message: 'same?',
    assistant_message: 'answer ' + i,
  }));
  assert.deepEqual(
    historyTurns(items).map((t) => t.id),
    ['1', '2']
  );
});
test('429 respects Retry-After, keeps quota distinct and never automatically replays', async (t) => {
  for (const [detail, delay, expected] of [
    ['busy', '7', /7 seconds/],
    ['busy', null, /shortly/],
    ['Active session quota reached', null, /quota/],
  ]) {
    const fake = t.mock.method(globalThis, 'fetch', async (_url, options) => {
      assert.equal(options.headers.get('Authorization'), 'Bearer local-test');
      return Response.json(
        { detail },
        { status: 429, headers: delay ? { 'Retry-After': delay } : {} }
      );
    });
    await assert.rejects(request('local-test', '/sessions', { method: 'POST' }), expected);
    assert.equal(fake.mock.callCount(), 1);
    fake.mock.restore();
  }
});

test('partial tokens never display citation IDs before final validation', async () => {
  for (const label of [tag, tag.replace('[', '【').replace(']', '】')]) {
    const pieces = ['**Answer** ', ...label, '.'];
    const body =
      pieces.map((token) => 'data: ' + JSON.stringify({ token }) + '\n\n').join('') +
      terminal([source]);
    const result = await readAnswer(stream(body), (text) => assert.match(text, /^Answer \.?$/));
    assert.equal(result.text, pieces.join(''));
    assert.equal(citations(result.text, result.sources)[1].number, 1);
  }
});

test('missing documents do not invalidate a live workspace', async (t) => {
  for (const [detail, sessionUnavailable] of [
    ['Document not found', false],
    ['Session not found', true],
  ]) {
    const fake = t.mock.method(globalThis, 'fetch', async () =>
      Response.json({ detail }, { status: 404 })
    );
    await assert.rejects(request('local-test', '/documents'), { status: 404, sessionUnavailable });
    fake.mock.restore();
  }
});

test('a refusal suppresses citations even when the final event includes sources', async () => {
  const body = meta + 'data: {"token":"Insufficient evidence."}\n\n' + terminal([source], true);
  const answer = await readAnswer(stream(body), () => {});
  assert.equal(answer.refusal, true);
  assert.deepEqual(answer.sources, []);
});

test('upload preserves the active session, file order and cancellation signal', async (t) => {
  const { signal } = new AbortController();
  const api = workspaceApi('local-test', signal);
  const files = ['first.pdf', 'second.pdf'].map((name) => new File([name], name));
  const fake = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(new URL(url).pathname, '/api/documents/upload');
    assert.equal(options.method, 'POST');
    assert.equal(options.signal, signal);
    assert.equal(options.body.get('session_id'), 'session-one');
    assert.deepEqual(
      options.body.getAll('files').map((file) => file.name),
      ['first.pdf', 'second.pdf']
    );
    return Response.json({});
  });
  await api.upload('session-one', files);
  assert.equal(fake.mock.callCount(), 1);
});

test('an HTML response cannot appear as a completed streamed answer', async (t) => {
  t.mock.method(
    globalThis,
    'fetch',
    async () =>
      new Response('<html>Unavailable</html>', {
        headers: { 'Content-Type': 'text/html' },
      })
  );
  const api = workspaceApi('local-test', new AbortController().signal);
  await assert.rejects(
    api.ask('session-one', 'Question?', () => assert.fail('Unexpected text')),
    /interrupted/i
  );
});
