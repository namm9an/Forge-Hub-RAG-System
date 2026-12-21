import test from 'node:test';
import assert from 'node:assert/strict';
import { citations } from '../../apps/frontend/lib/workspace.ts';

function check(parse) {
  for (let page = 1; page <= 32; page++) {
    const source = { filename: 'Atlas.pdf', id: 'ref-' + page, page_number: page };
    const tag = '[Doc: Atlas.pdf, Page: ' + page + ', Chunk: ref-' + page + ']';
    const wrong = tag.replace('Page: ' + page, 'Page: ' + (page + 1));
    const refs = parse(tag + wrong + tag, [source]);
    assert.equal(refs[2], wrong);
    assert.deepEqual(
      refs.filter((part) => typeof part !== 'string'),
      [
        { source, number: 1 },
        { source, number: 1 },
      ]
    );
    assert.deepEqual(parse(tag, []), [tag]);
  }
}

test('citations retain unknown pages as text and number repeated sources once', () =>
  check(citations));

const source = {
  id: 'a',
  document_id: 'd1',
  filename: 'Manual.pdf',
  page_number: 3,
  content: 'A page',
};
const tag = '[Doc: Manual.pdf, Page: 3, Chunk: a]';
test('only exact cited sources get numbers, in order of mention, including repeats', () => {
  const second = { ...source, id: 'b', document_id: 'd2' };
  const text =
    tag +
    tag.replace(': a]', ': b]') +
    tag +
    tag.replace('3', '8') +
    tag.replace('Manual', 'Other') +
    tag.replace(': a]', ': missing]');
  const refs = citations(text, [second, source]).filter((p) => typeof p !== 'string');
  assert.deepEqual(
    refs.map((p) => [p.number, p.source.document_id]),
    [
      [1, 'd1'],
      [2, 'd2'],
      [1, 'd1'],
    ]
  );
  assert.deepEqual(citations(tag, []), [tag]);
});
