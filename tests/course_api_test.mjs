// Local test for api/course.js against the encrypted rows file produced by
// tools/upload_banks.py. Run from the repo root after an upload (or dry run):
//   node tests/course_api_test.mjs
// Reads .course-bank-key and bank-rows.json (both gitignored). The test
// decrypts one bank itself only to construct correct/incorrect submissions;
// the API responses under test must never contain answers before submit.
import assert from 'node:assert';
import crypto from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = join(dirname(fileURLToPath(import.meta.url)), '..');
const keyB64 = readFileSync(process.env.COURSE_BANK_KEY_FILE || join(repo, '.course-bank-key'), 'utf8').trim();
const rows = JSON.parse(readFileSync(join(repo, 'bank-rows.json'), 'utf8'));

process.env.COURSE_BANK_KEY = keyB64;
process.env.COURSE_BANK_FILE = join(repo, 'bank-rows.json');
process.env.COURSE_BANK_TEST_UID = 'test-user';
const { default: handler } = await import('../api/course.js');

async function call(body, { method = 'POST' } = {}) {
  const req = { method, headers: {}, body };
  const res = {
    statusCode: null, headers: {}, text: '',
    setHeader(k, v) { this.headers[k] = v; },
    end(t) { this.text = t; },
  };
  await handler(req, res);
  return { status: res.statusCode, json: JSON.parse(res.text) };
}

function decryptBank(bank) {
  const row = rows.find((r) => r.lesson_id === `bank:${bank}`);
  assert(row, `row for ${bank} in bank-rows.json`);
  const d = crypto.createDecipheriv(
    'aes-256-gcm', Buffer.from(keyB64, 'base64'), Buffer.from(row.body.iv, 'base64'));
  d.setAuthTag(Buffer.from(row.body.tag, 'base64'));
  const plain = Buffer.concat([
    d.update(Buffer.from(row.body.cipher, 'base64')), d.final()]);
  return JSON.parse(plain.toString('utf8'));
}

// Rows file sanity: 594 banks, 23760 questions.
assert.equal(rows.length, 594, 'expected 594 bank rows');
const totals = {};
for (const r of rows) totals[r.body.course] = (totals[r.body.course] || 0) + r.body.count;
assert.deepEqual(totals, { python: 3980, spark: 3860, mle: 3980, ds: 3980, ai: 3980, ml: 3980 });
console.log('ok rows: 594 banks, python 3980 + spark 3860 + mle 3980 + ds 3980 + ai 3980 + ml 3980 = 23760');

// Start: shuffled, complete, and free of answer material.
const bank = 'python:m1:t1:test';
const first = await call({ action: 'start', bank });
assert.equal(first.status, 200);
assert.equal(first.json.bank, bank);
assert.equal(first.json.pass_pct, 80);
assert(first.json.sitting && first.json.title);
const truth = decryptBank(bank);
assert.equal(first.json.questions.length, truth.length);
assert.deepEqual(
  first.json.questions.map((q) => q.id).sort(),
  truth.map((q) => q.id).sort());
for (const q of first.json.questions) {
  assert.deepEqual(Object.keys(q).sort(), ['id', 'image', 'options', 'question'],
    'served question must carry no answer/explanation/source fields');
  assert.equal(q.options.length, 4);
  const src = truth.find((t) => t.id === q.id);
  assert.deepEqual([...q.options].sort(), [...src.options].sort());
  if (q.image) assert(!q.image.includes('/'), 'image must be a basename');
}
console.log(`ok start: ${truth.length} questions, no answer fields`);

// Fresh shuffle on every start (retry a few times; identical order twice in
// a row for 60 questions x 4 options is effectively impossible).
const orderOf = (r) => r.json.questions.map((q) => `${q.id}:${q.options.join('|')}`).join(';');
let shuffled = false;
for (let i = 0; i < 5 && !shuffled; i++) {
  const again = await call({ action: 'start', bank });
  assert.equal(again.status, 200);
  shuffled = orderOf(again) !== orderOf(first);
}
assert(shuffled, 'two starts returned identical question+option order');
console.log('ok start: order reshuffled between sittings');

// Placement and Spark banks serve too.
for (const b of ['python:placement:part1', 'spark:placement:part4', 'spark:m10:module', 'spark:s5:section',
                 'mle:placement:part1', 'mle:m1:t1:review', 'mle:m10:module', 'mle:s5:section',
                 'ds:placement:part1', 'ds:m1:t1:review', 'ds:m10:module', 'ds:s5:section',
                 'ai:placement:part1', 'ai:m1:t1:review', 'ai:m10:module', 'ai:s5:section',
                 'ml:placement:part1', 'ml:m1:t1:review', 'ml:m10:module', 'ml:s5:section']) {
  const r = await call({ action: 'start', bank: b });
  assert.equal(r.status, 200, b);
  assert.equal(r.json.questions.length, decryptBank(b).length, b);
}
const placement = await call({ action: 'start', bank: 'python:placement:part1' });
assert.equal(placement.json.questions.length, 20);
console.log('ok start: placement (20), spark, mle, ds, ai and ml banks serve');
const mleTitle = await call({ action: 'start', bank: 'mle:m1:t1:test', count: 1 });
assert.equal(mleTitle.status, 200);
assert(mleTitle.json.title.startsWith('ML Engineering'), mleTitle.json.title);
const dsTitle = await call({ action: 'start', bank: 'ds:m1:t1:test', count: 1 });
assert.equal(dsTitle.status, 200);
assert(dsTitle.json.title.startsWith('Data Science'), dsTitle.json.title);
const aiTitle = await call({ action: 'start', bank: 'ai:m1:t1:test', count: 1 });
assert.equal(aiTitle.status, 200);
assert(aiTitle.json.title.startsWith('Artificial Intelligence'), aiTitle.json.title);
// AI shuffle: a fresh start reshuffles questions and options.
const aiBank = 'ai:m5:t1:test';
const aiFirst = await call({ action: 'start', bank: aiBank });
assert.equal(aiFirst.status, 200);
let aiShuffled = false;
for (let i = 0; i < 5 && !aiShuffled; i++) {
  const again = await call({ action: 'start', bank: aiBank });
  assert.equal(again.status, 200);
  aiShuffled = orderOf(again) !== orderOf(aiFirst);
}
assert(aiShuffled, 'two ai starts returned identical question+option order');
console.log('ok start: ai title, ai order reshuffled between sittings');
const mlTitle = await call({ action: 'start', bank: 'ml:m1:t1:test', count: 1 });
assert.equal(mlTitle.status, 200);
assert(mlTitle.json.title.startsWith('Machine Learning'), mlTitle.json.title);
// ML shuffle: a fresh start reshuffles questions and options.
const mlBank = 'ml:m5:t1:test';
const mlFirst = await call({ action: 'start', bank: mlBank });
assert.equal(mlFirst.status, 200);
let mlShuffled = false;
for (let i = 0; i < 5 && !mlShuffled; i++) {
  const again = await call({ action: 'start', bank: mlBank });
  assert.equal(again.status, 200);
  mlShuffled = orderOf(again) !== orderOf(mlFirst);
}
assert(mlShuffled, 'two ml starts returned identical question+option order');
console.log('ok start: ml title, ml order reshuffled between sittings');

// Submit all-correct -> 100%, passed, explanations returned only now.
const correctAnswers = Object.fromEntries(truth.map((q) => [q.id, q.answer]));
const good = await call({ action: 'submit', sitting: first.json.sitting, answers: correctAnswers });
assert.equal(good.status, 200);
assert.equal(good.json.score, good.json.total);
assert.equal(good.json.pct, 100);
assert.equal(good.json.passed, true);
assert.equal(good.json.results.length, truth.length);
assert(good.json.results.every((r) => r.correct && r.correct_answer && r.explanation));
console.log('ok submit: all-correct scores 100% and passes');

// Submit all-wrong -> 0%, not passed.
const wrongAnswers = Object.fromEntries(
  first.json.questions.map((q) => [q.id, q.options.find((o) => o !== correctAnswers[q.id])]));
const bad = await call({ action: 'submit', sitting: first.json.sitting, answers: wrongAnswers });
assert.equal(bad.status, 200);
assert.equal(bad.json.score, 0);
assert.equal(bad.json.passed, false);
console.log('ok submit: all-wrong scores 0% and fails');

// Count: a DL-style sitting samples `count` questions server-side after the
// shuffle; the sitting token binds only the served questions.
const sampled = await call({ action: 'start', bank, count: 10 });
assert.equal(sampled.status, 200);
assert.equal(sampled.json.questions.length, 10);
assert.equal(sampled.json.total, 10);
assert.equal(new Set(sampled.json.questions.map((q) => q.id)).size, 10);
for (const q of sampled.json.questions)
  assert.deepEqual(Object.keys(q).sort(), ['id', 'image', 'options', 'question']);
const sampledGood = await call({ action: 'submit', sitting: sampled.json.sitting,
  answers: Object.fromEntries(sampled.json.questions.map((q) => [q.id, correctAnswers[q.id]])) });
assert.equal(sampledGood.json.total, 10);
assert.equal(sampledGood.json.pct, 100);
assert.equal(sampledGood.json.passed, true);
for (const count of [0, -1, 1.5, '10', 101])
  assert.equal((await call({ action: 'start', bank, count })).status, 400, `count ${count}`);
console.log('ok start: count samples 10, bad counts rejected');

// Tampered sitting (payload or signature) is rejected.
const [data, sig] = first.json.sitting.split('.');
const forgedPayload = Buffer.from(JSON.stringify({
  bank, qids: truth.map((q) => q.id), exp: 9999999999, uid: 'test-user',
})).toString('base64url');
for (const sitting of [`${forgedPayload}.${sig}`, `${data}.${'0'.repeat(sig.length)}`, 'garbage']) {
  const r = await call({ action: 'submit', sitting, answers: correctAnswers });
  assert.equal(r.status, 400, `tampered sitting must be rejected: ${sitting.slice(0, 24)}...`);
}
console.log('ok submit: tampered sittings rejected');

// Method / bank / auth guards.
assert.equal((await call({ action: 'start', bank }, { method: 'GET' })).status, 405);
assert.equal((await call({ action: 'start', bank: 'python:nope' })).status, 400);
assert.equal((await call({ action: 'start', bank: 'python:m99:t1:test' })).status, 404);
delete process.env.COURSE_BANK_TEST_UID;
assert.equal((await call({ action: 'start', bank })).status, 401);
process.env.COURSE_BANK_TEST_UID = 'test-user';
console.log('ok guards: 405 / 400 / 404 / 401');

console.log('ALL COURSE API TESTS PASSED');
