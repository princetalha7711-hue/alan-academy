// node tests/review.test.mjs : marking adds up, refuses incomplete replies, and the whole API path works with a fake AI provider.
import assert from 'node:assert';
process.env.SUPABASE_URL = 'https://db.test'; process.env.SUPABASE_ANON_KEY = 'a'; process.env.LLM_API_KEY = 'k';
const { RUBRIC } = await import('../content/majors.js'); const { reviewPrompts, mergeReview } = await import('../api/_review.js'); const handler = (await import('../api/alan.js')).default;
for (const n of [3, 4, 5]) {
  const ps = reviewPrompts(n, { code: 'x'.repeat(50000), report: 'y'.repeat(50000), output: 'z'.repeat(50000), data: 'measles' });
  assert.deepEqual(ps.flatMap((p) => p.ids).sort(), RUBRIC[n].map(([i]) => i).sort()); // every point is marked exactly once
  ps.forEach((p) => assert(p.sys.length + p.user.length < 25000, `prompt too long: ${p.sys.length + p.user.length}`));
  const rep = (lv) => ps.map((p) => ({ points: Object.fromEntries(p.ids.map((i) => [i, { level: lv, why: 'w', fix: 'f' }])) }));
  assert.equal(mergeReview(n, ps, rep('met')).score, 100); assert.equal(mergeReview(n, ps, rep('partly')).score, 50); assert.equal(mergeReview(n, ps, rep('missing')).score, 0);
  const bad = rep('met'); delete bad[0].points[ps[0].ids[0]]; assert.equal(mergeReview(n, ps, bad), null); assert.equal(mergeReview(n, ps, [rep('met')[0], null]), null);
}
let calls = [], limit = false;
globalThis.fetch = async (u, o) => {
  const J = (b, s = 200) => ({ ok: s < 400, status: s, json: async () => b });
  if (u.includes('/auth/')) return J({ id: 'u' }); if (u.includes('bump_usage')) return J(1);
  const b = JSON.parse(o.body); calls.push(b); if (limit && b.model.includes('120b')) return J({ error: {} }, 429);
  const sys = b.messages[0].content; if (sys.includes('You interview')) return J({ choices: [{ message: { content: '{"ready":true,"reply":"Good"}' } }] });
  const ids = [...sys.matchAll(/^- (\w+): /gm)].map((x) => x[1]); return J({ choices: [{ message: { content: JSON.stringify({ points: Object.fromEntries(ids.map((i) => [i, { level: 'met', why: 'a', fix: '' }])), mistakes: [], good: ['g'], next: ['n'], pursue: 'yes', effort: 'strong' }) } }] });
};
const post = async (body) => { let out; const res = { setHeader() {}, end: (x) => { out = JSON.parse(x); } }; await handler({ method: 'POST', headers: { authorization: 'Bearer t' }, body }, res); return { status: res.statusCode, ...out }; };
const work = { mode: 'review', project: 5, code: 'import pandas as pd\n'.repeat(3), report: 'r'.repeat(200) };
let r = await post(work); assert.equal(r.data.score, 100); assert.equal(r.data.pursue, 'yes'); assert.equal(calls.length, 2);
limit = true; r = await post(work); assert.equal(r.data.small, true); limit = false;
assert.equal((await post({ ...work, project: 1 })).status, 400); assert.equal((await post({ ...work, report: '' })).status, 400); assert.equal((await post({ mode: 'coach', project: 2, step: 99 })).status, 400);
r = await post({ mode: 'coach', project: 2, step: 0, messages: [{ role: 'user', content: 'hi' }] }); assert.deepEqual(r.data, { ready: true, reply: 'Good' });
console.log('marking and coaching: all good');
