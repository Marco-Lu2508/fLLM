// Tests of the pure parts of the model dialog (modelpicker.js): what is said about a model before it is loaded.
// Run from the repository root:  node rust/engine/src/webui/tests/modelpicker.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'modelpicker.js'), 'utf8');
const begin = src.indexOf('// @pure-begin');
const end = src.indexOf('// @pure-end');
assert(begin >= 0 && end > begin, 'pure block markers not found in modelpicker.js');
const fill = (key, ...vals) => String(key).replace(/\{(\d+)\}/g, (_, i) => String(vals[Number(i)] ?? `{${i}}`));
const { mtpSummary, factRows, cleanPathText, kvBitsPerElement, loadEstimate, estimateText } = new Function('tr', 'trPlural', 'uiFormatNumber', `${src.slice(begin, end)}\nreturn { mtpSummary, factRows, cleanPathText, kvBitsPerElement, loadEstimate, estimateText };`)(
  // English identity with placeholder fill: the pure block returns keys, models.js tr()s them
  fill,
  (key, n, ...vals) => fill(key, n, ...vals),
  (n) => new Intl.NumberFormat('en-US').format(n),
);

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

test('heads are described honestly: present, absent, blocked, unknown', () => {
  assert(/Built-in multi-token prediction heads were found/.test(mtpSummary({ mtp: true })));
  assert(/has no multi-token prediction heads/.test(mtpSummary({ mtp: false })));
  assert(/cannot be rolled back/.test(mtpSummary({ mtp: true, speculation_blocked: 'Speculative decoding does not work: state that cannot be rolled back.' })), 'a blocked architecture is explained, not offered');
  assert(/known once the files are on this computer/.test(mtpSummary({ mtp: null })));
  assert.strictEqual(mtpSummary(null), '');
});

test('the facts list leaves out what is not known and says whether it fits', () => {
  const rows = factRows({ ok: true, format: 'GGUF file', size_bytes: 5.5 * 1073741824, files: 1, architecture: 'llama', quantization: 'Q4_K_M', context_length: 32768, fits: true });
  assert.deepStrictEqual(rows.map((r) => r[0]), ['Format', 'Size', 'Architecture', 'Quantization', 'Context length', 'Memory']);
  assert.strictEqual(rows[1][1], '5.5 GB');
  assert.strictEqual(rows[4][1], '32,768 tokens');
  const split = factRows({ ok: true, format: 'GGUF file, split into 3 parts', size_bytes: 3 * 1073741824, files: 3 });
  assert.strictEqual(split[1][1], '3.0 GB in 3 files');
  assert.strictEqual(factRows({ ok: true, format: 'x', fits: false }).pop()[1], 'May not fit into the free memory');
  assert.deepStrictEqual(factRows({ ok: false, problem: 'x' }), []);
});

test('quotes and spaces around a pasted path are removed', () => {
  assert.strictEqual(cleanPathText('  "C:\\Models\\a b\\m.gguf" '), 'C:\\Models\\a b\\m.gguf');
  assert.strictEqual(cleanPathText("'owner/name:Q4_K_M'"), 'owner/name:Q4_K_M');
});

const GB = 1073741824;
const facts = { ok: true, size_bytes: 5 * GB, context_length: 32768, kv_elems_per_token: 4 * 8 * 2 * 128 };
test('the estimate adds weights, conversation memory and a margin', () => {
  const e = loadEstimate(facts, { context: '4096', kv_cache_type: 'f16', max_seqs: '2' }, 24 * GB);
  assert.strictEqual(e.kv, Math.ceil(facts.kv_elems_per_token * 16 / 8 * 4096 * 2));
  assert.strictEqual(e.total, e.weights + e.kv + e.margin);
  assert.strictEqual(e.status, 'fits');
});
test('a smaller memory type shrinks the conversation memory', () => {
  const f16 = loadEstimate(facts, { context: '8192', kv_cache_type: 'f16' }, 8 * GB).kv;
  const q8 = loadEstimate(facts, { context: '8192', kv_cache_type: 'q8_0' }, 8 * GB).kv;
  assert(q8 < f16 * 0.6 && q8 > f16 * 0.5);
  assert.strictEqual(kvBitsPerElement('nonsense'), 16);
});
test('auto context is capped at 8192 and too little memory is called out', () => {
  const e = loadEstimate(facts, { context: '' }, 4 * GB);
  assert.strictEqual(e.context, 8192);
  assert.strictEqual(e.status, 'too_big');
  assert(/does not fit/.test(estimateText(e)));
});
test('tight, unknown memory, unknown model and over-trained contexts', () => {
  assert.strictEqual(loadEstimate(facts, { context: "4096" }, 5.65 * GB).status, 'tight');
  assert.strictEqual(loadEstimate(facts, {}, 0).status, 'unknown');
  assert.strictEqual(loadEstimate(null, {}, 8 * GB), null);
  assert.strictEqual(estimateText(null), '');
  assert.strictEqual(loadEstimate({ ...facts, kv_elems_per_token: null }, { context: '4096' }, 40 * GB).kv, null);
  assert(loadEstimate(facts, { context: '65536' }, 80 * GB).overTrained);
});

console.log(`${n} tests passed`);
