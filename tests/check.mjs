// Offline checks: content integrity + every code exercise passes with its reference solution.
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = dirname(fileURLToPath(import.meta.url));
import { COURSES, ALL_MODULES } from '../content/courses.js';
import { LESSONS_A } from '../content/lessons-a.js';
import { LESSONS_B } from '../content/lessons-b.js';
import { LIBRARY, BOOKS } from '../content/library.js';
import { GLANCE } from '../content/glance.js';
import { readdirSync } from 'node:fs';
import { RESEARCH_Q, UNIVERSITY, paperMap, tierOf } from '../content/research.js';

const L = { ...LESSONS_A, ...LESSONS_B };
let fail = 0;
const ok = (c, msg) => { if (!c) { fail++; console.error('FAIL', msg); } };

ok(COURSES.length === 7, 'seven courses');
const ids = new Set(ALL_MODULES.map((m) => m.id));
ok(ids.size === ALL_MODULES.length, 'unique module ids');
for (const [id, l] of Object.entries(L)) {
  ok(ids.has(id), `lesson ${id} is in the course map`);
  ok(l.sections?.length >= 3, `${id} has sections`);
  for (const q of [...l.quiz, ...l.sections.filter((s) => s.check).map((s) => s.check)])
    ok(q.options[q.answer] !== undefined, `${id} quiz answer index valid: ${q.q}`);
}
for (const item of LIBRARY) ok(/^\d{4}\.\d{4,5}$/.test(item.arxiv) && ids.has(item.after), `library ${item.title}`);

const dir = mkdtempSync(join(tmpdir(), 'aa-'));
// The answer key (tests/solutions.py) is kept out of the public repo. Without it, the
// structure checks and "starter must fail" checks still run; only "solution passes" is skipped.
const KEYS = existsSync(join(HERE, 'solutions.py'));
const SOL = KEYS ? JSON.parse(execFileSync('python3', ['-c', `import json,sys; sys.path.insert(0,sys.argv[1]); from solutions import SOL; print(json.dumps(SOL))`, HERE]).toString()) : null;
if (!KEYS) console.log('note: tests/solutions.py not found (public copy), skipping "solution passes" checks');
for (const [id, l] of Object.entries(L)) {
  if (l.practice?.type !== 'code') continue;
  const f = join(dir, `${id}.py`);
  if (SOL) {
    ok(SOL[id], `solution exists for ${id}`);
    writeFileSync(f, `${l.practice.setup || ''}\n${SOL[id] || ''}\n${l.practice.tests}\n`);
    try { const out = execFileSync('python3', ['-I', f]).toString(); ok(out.includes('All tests passed'), `${id} tests pass`); }
    catch (e) { ok(false, `${id} tests pass: ${e.stderr}`); }
  }
  // starter code alone must NOT pass (tests actually test something)
  writeFileSync(f, `${l.practice.setup || ''}\n${l.practice.starter}\n${l.practice.tests}\n`);
  try { execFileSync('python3', ['-I', f], { stdio: 'pipe' }); ok(false, `${id} starter should fail`); } catch { /* expected */ }
}
const arx = new Set(LIBRARY.map((b) => b.arxiv)); ok(arx.size === LIBRARY.length, 'no duplicate library papers');
for (const [id, qs] of Object.entries(RESEARCH_Q)) { ok(arx.has(id), `research source ${id}`); for (const r of qs) ok(arx.has(r.paper) && r.page > 0 && r.q && r.how, `research follow-up ${id} -> ${r.paper}`); }
for (const b of LIBRARY) { const m = paperMap(b.arxiv); ok([...m.first, ...m.next, ...m.similar].every((x) => arx.has(x) && x !== b.arxiv), `paper map ${b.arxiv}`); ok(['beginner', 'intermediate', 'advanced'].includes(tierOf(b)), `tier ${b.arxiv}`); }
for (const u of UNIVERSITY) ok(/^https:\/\//.test(u.url) && u.title && u.course, `university ${u.code}`);
// Books shelf: valid fields, no duplicate titles, six core books per track.
{ const tracks = new Set(COURSES.map((c) => c.id)), seen = new Set();
  for (const b of BOOKS) {
    if (!b.title || !b.by || !tracks.has(b.course) || ![1, 2, 3].includes(b.level) || !['free', 'paid'].includes(b.access)) { console.error('bad book', b.title); fail++; }
    if (b.url && !/^https?:\/\//.test(b.url)) { console.error('bad book url', b.title); fail++; }
    const k = b.title.toLowerCase(); if (seen.has(k)) { console.error('duplicate book', b.title); fail++; } seen.add(k);
  }
  for (const t of tracks) { const n = BOOKS.filter((b) => b.core && b.course === t).length; if (n !== 6) { console.error(`track ${t} has ${n} core books, want 6`); fail++; } }
}
const LONG = [0, 0];
// At a glance: every hand-written lesson has a definition, 4+ key terms and a well-formed comparison table.
for (const f of readdirSync(new URL('../content/long/', import.meta.url))) {
  const LL = Object.values(await import(`../content/long/${f}`))[0];
  for (const id of Object.keys(LL)) { const g = GLANCE[id];
    const good = g && g.definition?.length > 40 && g.terms?.length >= 4 && g.terms.every((t) => t.length === 2 && t[0] && t[1]) && g.compare?.head?.length >= 2 && g.compare.rows.length >= 3 && g.compare.rows.every((r) => r.length === g.compare.head.length);
    if (!good) { console.error('at a glance missing or malformed', id); fail++; } }
  // Length must not give the answer away: the right option may be strictly the longest in at most 60% of a lesson's questions.
  for (const [id, l] of Object.entries(LL)) {
    const qs = [...(l.quiz || []), ...l.sections.filter((s) => s.check).map((s) => s.check)];
    const n = qs.filter((q) => { const len = q.options.map((o) => o.length); return len[q.answer] > Math.max(...len.filter((_, i) => i !== q.answer)); }).length;
    LONG[0] += n; LONG[1] += qs.length;
    if (qs.length && n / qs.length > 0.6) { console.error(`${id}: right option is the longest in ${n} of ${qs.length} questions`); fail++; }
  }
}
if (LONG[0] / LONG[1] > 0.3) { console.error(`right option is the longest in ${LONG[0]} of ${LONG[1]} questions (max 30%)`); fail++; }
console.log(fail ? `${fail} check(s) failed` : `All checks passed (${Object.keys(L).length} lessons, ${ALL_MODULES.length} modules, ${LIBRARY.length} library items, ${BOOKS.length} books)`);
process.exit(fail ? 1 : 0);
