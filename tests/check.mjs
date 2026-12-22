// Offline checks: content integrity + every code exercise passes with its reference solution.
import { execFileSync } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = dirname(fileURLToPath(import.meta.url));
import { COURSES, ALL_MODULES } from '../content/courses.js';
import { LESSONS_A } from '../content/lessons-a.js';
import { LESSONS_B } from '../content/lessons-b.js';
import { LIBRARY } from '../content/library.js';

const L = { ...LESSONS_A, ...LESSONS_B };
let fail = 0;
const ok = (c, msg) => { if (!c) { fail++; console.error('FAIL', msg); } };

ok(COURSES.length === 5, 'five courses');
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
const sols = execFileSync('python3', ['-c', `import json,sys; sys.path.insert(0,sys.argv[1]); from solutions import SOL; print(json.dumps(SOL))`, HERE]).toString();
const SOL = JSON.parse(sols);
for (const [id, l] of Object.entries(L)) {
  if (l.practice?.type !== 'code') continue;
  ok(SOL[id], `solution exists for ${id}`);
  const f = join(dir, `${id}.py`);
  writeFileSync(f, `${l.practice.setup || ''}\n${SOL[id] || ''}\n${l.practice.tests}\n`);
  try { const out = execFileSync('python3', ['-I', f]).toString(); ok(out.includes('All tests passed'), `${id} tests pass`); }
  catch (e) { ok(false, `${id} tests pass: ${e.stderr}`); }
  // starter code alone must NOT pass (tests actually test something)
  writeFileSync(f, `${l.practice.setup || ''}\n${l.practice.starter}\n${l.practice.tests}\n`);
  try { execFileSync('python3', ['-I', f], { stdio: 'pipe' }); ok(false, `${id} starter should fail`); } catch { /* expected */ }
}
console.log(fail ? `${fail} check(s) failed` : `All checks passed (${Object.keys(L).length} lessons, ${ALL_MODULES.length} modules, ${LIBRARY.length} library items)`);
process.exit(fail ? 1 : 0);
