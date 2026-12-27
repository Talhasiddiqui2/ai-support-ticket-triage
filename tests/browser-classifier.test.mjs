import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {classify, classifyBatch} from '../docs/classifier.mjs';

const records = ['train', 'evaluation'].flatMap(name => JSON.parse(
  readFileSync(new URL('../data/' + name + '.json', import.meta.url), 'utf8')
));
const texts = records.map(record => record.text).concat([
  'quantum nebula telescope', 'refund planetary telescope waterfall nebula',
  'alice@example.com refund', '123456', '😀', 'account password reset login',
  'constructor payment refund', 'billing payment áéí refund'
]);
test('browser model matches Python predictions and confidence scores', () => {
  const expected = JSON.parse(execFileSync('python', ['-c',
    'import json,sys; from dataclasses import asdict; from triage import load_model; m=load_model(); print(json.dumps([asdict(m.predict(t)) for t in json.load(sys.stdin)]))'
  ], {input: JSON.stringify(texts), cwd: new URL('..', import.meta.url), encoding: 'utf8'}));
  assert.deepEqual(texts.map(classify), expected);
});
test('batch keeps index, counts queues and excludes input text', () => {
  const batch = classifyBatch(['invoice payment refund', 'quantum nebula telescope']);
  assert.deepEqual(batch.summary, {total: 2, auto_routed: 1, human_review: 1, routes: {billing: 1, 'human-review': 1}});
  assert.deepEqual(batch.results.map(result => result.index), [0, 1]);
  assert.equal(batch.results.some(result => 'text' in result), false);
});
test('invalid tickets and oversized batches are rejected', () => {
  for (const input of [[], Array(51).fill('refund'), [''], ['x'.repeat(5001)], [42]]) {
    assert.throws(() => classifyBatch(input));
  }
  assert.equal(classifyBatch(Array(50).fill('invoice refund')).summary.total, 50);
});
