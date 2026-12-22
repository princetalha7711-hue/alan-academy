// Validates a long-form lesson file or a project file against content/SPEC.md and runs its exercises.
// Usage: node tests/check_long.mjs content/long/ml-l1.js [content/projects/ml.js ...]
import { execFileSync } from 'node:child_process';
import { writeFileSync, mkdtempSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve, basename, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { ALL_MODULES } from '../content/courses.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const MOD = new Map(ALL_MODULES.map((m) => [m.id, m]));
const VISUALS = new Set('aimap search composite rag split gd tree forest threshold neuron activations backprop lifecycle api drift spark lazy catalyst'.split(' '));
const SLOP = /\b(delve|dive into|let's explore|in today's fast-paced|unlock the|crucial to note|game[- ]changer|tapestry)\b/i;
let fail = 0; const errs = [];
const bad = (m) => { fail++; errs.push(m); };
const words = (s) => (String(s || '').match(/\b[\w'-]+\b/g) || []).length;
const qOk = (q, where) => { if (!q || typeof q.q !== 'string' || !Array.isArray(q.options) || q.options.length < 3 || !Number.isInteger(q.answer) || !q.options[q.answer] || !q.why) bad(`${where}: malformed question ${JSON.stringify(q)?.slice(0, 80)}`); };
const svgOk = (svg, where) => { if (!/^<svg[\s\S]*<\/svg>$/.test(svg.trim()) || /<script|foreignObject|href=|\son\w+\s*=/i.test(svg)) bad(`${where}: figure svg invalid or unsafe`); };

function py(code) {
  const f = join(mkdtempSync(join(tmpdir(), 'cl-')), 'x.py'); writeFileSync(f, code);
  try { return { ok: true, out: execFileSync('python3', ['-I', f], { stdio: 'pipe', timeout: 60000 }).toString() }; }
  catch (e) { return { ok: false, out: String(e.stderr || e.message).slice(-600) }; }
}
let NOKEYS_NOTED = false;
function solutionsFor(file) {
  const solFile = join(HERE, 'solutions', basename(file).replace(/\.js$/, '.py'));
  const projSol = file.includes('/projects/') ? join(HERE, 'solutions', `proj-${basename(file).replace(/\.js$/, '')}.py`) : null;
  const target = projSol || solFile;
  if (!existsSync(target)) { if (!NOKEYS_NOTED) { console.log('note: answer keys not found (public copy), skipping solution runs'); NOKEYS_NOTED = true; } return null; }
  return JSON.parse(execFileSync('python3', ['-c', 'import json,runpy,sys; print(json.dumps(runpy.run_path(sys.argv[1])["SOL"]))', target]).toString());
}

async function checkLessons(file) {
  const data = (await import(pathToFileURL(resolve(file)))).default;
  const SOL = solutionsFor(file);
  for (const [id, L] of Object.entries(data)) {
    const w = `${id}`;
    if (!MOD.has(id)) bad(`${w}: id not in course map`);
    const total = L.sections?.reduce((s, x) => s + words(x.md), 0) + words(L.caseStudy?.md);
    if (!(L.sections?.length >= 6)) bad(`${w}: needs >= 6 sections`);
    if (!(total >= 1800)) bad(`${w}: only ${total} words (need >= 1800)`);
    if (!(L.objectives?.length >= 3)) bad(`${w}: objectives`);
    if (L.visual && !VISUALS.has(L.visual)) bad(`${w}: unknown visual ${L.visual}`);
    if (L.visualAt != null && !(Number.isInteger(L.visualAt) && L.visualAt >= 0 && L.visualAt < L.sections.length)) bad(`${w}: visualAt ${L.visualAt} is not a section`);
    const checks = L.sections.filter((s) => s.check); if (checks.length < 3) bad(`${w}: needs >= 3 section checks`);
    checks.forEach((s) => qOk(s.check, `${w} check`));
    const figs = L.sections.filter((s) => s.figure); if (!figs.length) bad(`${w}: needs >= 1 figure`);
    figs.forEach((s) => { svgOk(s.figure.svg || '', `${w} figure`); if (!s.figure.caption) bad(`${w}: figure caption`); });
    if (!L.caseStudy?.md || words(L.caseStudy.md) < 200) bad(`${w}: caseStudy too short`);
    if (!(L.mistakes?.length >= 4)) bad(`${w}: mistakes`);
    if (!(L.interview?.length >= 4) || L.interview.some((x) => !x.q || !x.a)) bad(`${w}: interview`);
    if (!(L.keyPoints?.length >= 5)) bad(`${w}: keyPoints`);
    if (!(L.quiz?.length >= 6)) bad(`${w}: quiz needs >= 6`); (L.quiz || []).forEach((q) => qOk(q, `${w} quiz`));
    if (!(L.reading?.length >= 2)) bad(`${w}: reading`);
    const all = JSON.stringify(L); const m = all.match(SLOP); if (m) bad(`${w}: filler phrase "${m[0]}"`);
    if (/https?:\/\//.test(JSON.stringify(L.reading || []))) bad(`${w}: no URLs in reading`);
    const P = L.practice;
    if (!P || !['code', 'written'].includes(P.type)) bad(`${w}: practice type`);
    else if (P.type === 'code') {
      if (SOL && !SOL[id]) bad(`${w}: no reference solution`);
      else {
        if (SOL) { const good = py(`${P.setup || ''}\n${SOL[id]}\n${P.tests}`); if (!good.ok || !good.out.includes('All tests passed')) bad(`${w}: solution fails tests: ${good.out}`); }
        const st = py(`${P.setup || ''}\n${P.starter}\n${P.tests}`); if (st.ok) bad(`${w}: starter passes tests (tests too weak)`);
      }
    } else if (!(P.rubric?.length >= 3)) bad(`${w}: written practice needs rubric`);
    console.log(`${id.padEnd(9)} ${String(total).padStart(5)} words  ${L.sections.length} sections  ${L.quiz?.length} quiz  ${P?.type}`);
  }
}

async function checkProject(file) {
  const p = (await import(pathToFileURL(resolve(file)))).default;
  const SOL = solutionsFor(file);
  for (const k of ['id', 'course', 'title', 'brief', 'data']) if (!p[k]) bad(`${file}: missing ${k}`);
  if (!(p.steps?.length >= 4)) bad(`${file}: needs >= 4 steps`);
  if (!(p.rubric?.length >= 3)) bad(`${file}: rubric`);
  let prev = '';
  p.steps.forEach((s, i) => {
    const key = `${p.id}:${i + 1}`;
    if (!SOL) { if (!s.tests || !s.starter) bad(`${key}: needs starter and tests`); return; } // later steps need earlier solutions to run
    if (!SOL[key]) { bad(`${key}: no solution`); return; }
    const good = py(`${s.setup || ''}\n${prev}\n${SOL[key]}\n${s.tests}`); if (!good.ok || !good.out.includes('All tests passed')) bad(`${key}: solution fails: ${good.out}`);
    const st = py(`${s.setup || ''}\n${prev}\n${s.starter}\n${s.tests}`); if (st.ok) bad(`${key}: starter passes tests`);
    prev += `\n${s.setup || ''}\n${SOL[key]}`;
  });
  console.log(`${p.id}: ${p.steps?.length} steps, ${words(p.brief) + p.steps.reduce((a, s) => a + words(s.md), 0)} words`);
}

for (const f of process.argv.slice(2)) await (f.includes('/projects/') ? checkProject(f) : checkLessons(f));
if (fail) { console.log(`\nFAIL (${fail})\n- ` + errs.join('\n- ')); process.exit(1); }
console.log('\nPASS');
