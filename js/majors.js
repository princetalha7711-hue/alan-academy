// The five major projects of the Python course: #/major/1 to #/major/5. Same screen as a lesson. app.js passes its helpers in as A.
import { MAJORS, DATA, RUBRIC, passed } from '/content/majors.js';
const REQUIRED = 4; // the independent project (5) is a bonus: reminders and the "finish first" message are about 1 to 4
const files = () => caches.open('keep-files'); // a student's own CSV stays on this device (too large for the account); sign-out deletes it
export const forgetFiles = () => (window.caches ? caches.delete('keep-files').then(() => caches.delete('keep-reminder')) : null);
const ref = (n) => `major:${n}`;
const read = (A, n) => { try { return JSON.parse(A.getCode(ref(n)) || '{}'); } catch { return {}; } };
export const isDone = (A, n) => A.S.progress.get(ref(n))?.status === 'completed';
export const nextMajor = (A) => MAJORS.slice(0, REQUIRED).find((m) => !isDone(A, m.n));

// ---------- course page rows and home card ----------
export function majorRows(A) {
  return `<details class="level" open><summary><span class="lvn">${A.I('trophy', 30)}</span><div><h2 class="h2" style="margin:0">Major projects</h2><div class="muted small">Real problems, real data. Less help each time, until you do everything yourself</div></div>${A.I('chevronDown')}</summary><div style="margin-top:var(--s4)">${MAJORS.map((m) => {
    const p = A.S.progress.get(ref(m.n)), d = p?.status === 'completed';
    return `<a class="module-row" href="#/major/${m.n}"><span class="list-row" style="border:0;padding:0"><span class="ix ${d ? 'done' : p ? 'started' : ''}">${d ? A.I('check', 16) : m.n}</span></span><div><div class="t">${A.esc(m.title)}</div><div class="muted small">${A.esc(m.blurb)}</div></div><span class="tag deep">${p?.score ? `${p.score} / 100` : A.esc(m.tag)}</span></a>`; }).join('')}</div></details>`;
}
export function homeCard(A, started) {
  const m = started && nextMajor(A); if (!m) return '';
  const p = A.S.progress.get(ref(m.n)), left = MAJORS.slice(0, REQUIRED).filter((x) => !isDone(A, x.n)).length;
  return `<div class="card panel-dark" style="border:0;margin-bottom:var(--s5)"><div class="row between"><div style="flex:1 1 300px"><div class="eyebrow">Finish this first · ${left} of ${REQUIRED} Python projects left</div><h2 class="h2" style="color:var(--night-text);margin:8px 0 4px">${A.esc(m.title)}</h2><p style="margin:0;color:var(--night-muted)">${p?.score ? `Your best mark is ${p.score}. You need ${m.target}, and Alan has already told you what to fix.` : p ? 'You started this one. An hour today keeps it alive.' : A.esc(m.blurb)}</p></div><a class="btn amber" href="#/major/${m.n}">${p ? 'Continue the project' : 'Start the project'} ${A.I('arrow', 16)}</a></div></div>`;
}
// Opening a lesson of another course while Python projects are unfinished: insist, but let the student decide. Once an hour at most.
export function finishFirst(A) {
  const m = nextMajor(A), key = `majornag:${A.S.user.id}`; if (!m) return;
  try { if (Date.now() - (+localStorage.getItem(key) || 0) < 36e5) return; localStorage.setItem(key, Date.now()); } catch { return; }
  const left = MAJORS.slice(0, REQUIRED).filter((x) => !isDone(A, x.n)).length, p = A.S.progress.get(ref(m.n));
  const d = A.modal(`<h2 class="h2" style="margin-top:0">Finish your Python projects first</h2><p>You still have <b>${left} of ${REQUIRED}</b> to do. ${p?.score ? `Your best mark is ${p.score} and you need ${m.target}.` : ''} The next one is:</p><p><b>${A.esc(m.title)}</b></p><p class="muted">Finishing one project teaches you more than starting three courses, and everything in the next course is easier once you have done it.</p><div class="row" style="margin-top:var(--s4)"><a class="btn" id="mgo" href="#/major/${m.n}">${p ? 'Continue the project' : 'Start the project'}</a><button class="btn line" id="mlater">Go on with this lesson</button></div>`);
  A.$('#mgo', d).onclick = () => d.close(); A.$('#mlater', d).onclick = () => d.close();
}

// ---------- reminders on this device ----------
// The service worker shows them: once a day in the background where the browser allows it (the installed app on Android and
// desktop Chrome or Edge), otherwise when the app is opened after a day away. ponytail: true push to a closed iPhone needs a push
// table, keys and a daily server job; add them if students ask.
export async function syncReminder(A, started) {
  if (!window.caches || !navigator.serviceWorker || !window.Notification) return;
  const m = started && nextMajor(A), box = await caches.open('keep-reminder'), old = await box.match('/reminder').then((r) => r?.json()).catch(() => null);
  if (!m) { if (old) await box.delete('/reminder'); return; }
  const p = A.S.progress.get(ref(m.n)), now = Date.now();
  await box.put('/reminder', new Response(JSON.stringify({ title: 'Your Python project is waiting', body: `${m.title}: ${p?.score ? `best mark ${p.score}, you need ${m.target}` : p ? 'you started it, now finish it' : 'start with the first step today'}. Finish it before the next course.`, url: `/#/major/${m.n}`, shown: old?.shown || now, seen: now })));
  if (Notification.permission === 'granted' && old && now - old.shown > 20 * 36e5) (await navigator.serviceWorker.ready).active?.postMessage('remind');
}
async function turnOn(A, b) {
  if (!window.Notification) return A.toast('This browser cannot show reminders. On an iPhone, first add the app to your Home Screen.', 6000);
  if (await Notification.requestPermission() !== 'granted') return A.toast('Reminders are blocked for this site. You can allow notifications in your browser settings.', 6000);
  await syncReminder(A, true); const reg = await navigator.serviceWorker.ready; let daily = false;
  try { await reg.periodicSync.register('remind', { minInterval: 24 * 36e5 }); daily = true; } catch { /* not installed, or not supported */ }
  await reg.showNotification('Reminders are on', { body: daily ? 'You will get one a day until your Python projects are finished.' : 'You will get one when you come back after a day away. Install the app to get them daily on Android.', icon: '/icon.svg', tag: 'remind' });
  b.textContent = 'Reminders are on'; b.disabled = true;
}

// ---------- running code on the project's files ----------
const csv = {}; const getData = (f) => (csv[f] ||= fetch(`/data/${f}`).then((r) => { if (!r.ok) throw new Error('The data file did not load. Check your connection.'); return r.text(); }).catch((e) => { delete csv[f]; throw e; }));
const PLOTS = `\nimport sys as _s\nif 'matplotlib.pyplot' in _s.modules:\n    import matplotlib.pyplot as _p, io as _i, base64 as _b\n    for _n in _p.get_fignums():\n        _f = _i.BytesIO(); _p.figure(_n).savefig(_f, format='png', dpi=85, bbox_inches='tight'); print('#@@png@@' + _b.b64encode(_f.getvalue()).decode())\n`;
async function runOn(fileMap, code, onStatus, tests = '') {
  const { runPython } = await import('/js/py.js'); let head = "import os as _o, sys as _s; _o.environ['MPLBACKEND'] = 'agg'; _m = _s.modules.get('matplotlib.pyplot'); _m and _m.close('all')";
  for (const [f, t] of Object.entries(fileMap)) head += `; _h = open(${JSON.stringify(f)}, 'w', encoding='utf-8'); _h.write(${JSON.stringify(t)}); _h.close()`; // one line, so line numbers only shift by one
  const r = await runPython(`${head}\n${code}\n${tests}${PLOTS}`, { onStatus, packages: true, timeout: 60000 });
  const imgs = [], out = (r.out || '').split('\n').filter((l) => (l.startsWith('#@@png@@') ? (imgs.push(l.slice(8)), false) : true)).join('\n').replace(/line (\d+)/g, (x, n) => (n > 1 ? `line ${n - 1}` : x)).trim();
  return { ok: r.ok, out, imgs };
}
const lab = (id, code, name, A, label = 'Run') => `<div class="lab"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>${name}<span style="margin-left:auto">Python in your browser</span></div><textarea class="editor" id="${id}" spellcheck="false" autocapitalize="off" aria-label="Your code">${A.esc(code)}</textarea><div class="actions"><button class="btn amber sm" id="${id}-run">${A.I('play', 16)}${label}</button></div><div class="out" id="${id}-out" aria-live="polite">Output appears here. The first run loads Python, which takes a few seconds.</div></div>`;
const show = (A, box, r) => { box.className = `out ${r.ok ? '' : 'err'}`; box.textContent = r.out || (r.imgs.length ? '(chart below)' : '(it ran, with no printed output)'); box.parentNode.querySelectorAll('img.plot').forEach((i) => i.remove()); r.imgs.forEach((b) => { const im = new Image(); im.className = 'plot'; im.alt = 'Chart drawn by your code'; im.src = `data:image/png;base64,${b}`; box.after(im); }); };
const tabs = (ed) => ed.addEventListener('keydown', (e) => { if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); ed.setRangeText('    ', ed.selectionStart, ed.selectionEnd, 'end'); ed.dispatchEvent(new Event('input')); } else if (e.key === 'Escape') ed.blur(); });

// ---------- reading the two uploaded files ----------
export async function readReport(f) {
  if (/\.docx$/i.test(f.name)) {
    const { unzipSync, strFromU8 } = await import('https://cdn.jsdelivr.net/npm/fflate@0.8.2/esm/browser.js');
    let z; try { z = unzipSync(new Uint8Array(await f.arrayBuffer()), { filter: (x) => x.name === 'word/document.xml' && x.originalSize < 2e7 }); } catch { throw new Error('This Word file could not be opened. Save it again as .docx and retry.'); }
    if (!z['word/document.xml']) throw new Error('This is not a Word document.');
    const x = new DOMParser().parseFromString(strFromU8(z['word/document.xml']), 'text/xml'), W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
    const text = [...x.getElementsByTagNameNS(W, 'p')].map((p) => [...p.getElementsByTagNameNS(W, '*')].map((e) => (e.localName === 't' ? e.textContent : e.localName === 'tab' ? '\t' : e.localName === 'br' ? '\n' : e.localName === 'drawing' ? '[picture]' : '')).join('')).join('\n');
    return text.replace(/\n{3,}/g, '\n\n').trim();
  }
  if (/\.(txt|md)$/i.test(f.name)) return (await f.text()).trim();
  throw new Error('Upload the report as a Word file (.docx).');
}
export async function readCode(f) {
  const t = await f.text(); if (/\.py$/i.test(f.name)) return { code: t.trim(), output: '' };
  if (!/\.ipynb$/i.test(f.name)) throw new Error('Upload your code as .py or .ipynb.');
  let nb; try { nb = JSON.parse(t); } catch { throw new Error('This notebook could not be read.'); }
  const s = (x) => (Array.isArray(x) ? x.join('') : String(x || '')), cells = (nb.cells || []).filter((c) => c.cell_type === 'code');
  return { code: cells.map((c, i) => `# --- cell ${i + 1} ---\n${s(c.source)}`).join('\n\n').trim(), output: cells.flatMap((c, i) => (c.outputs || []).map((o) => { const v = s(o.text) || s(o.data?.['text/plain']) || (o.ename ? `${o.ename}: ${o.evalue}` : ''); return `[cell ${i + 1}] ${o.data?.['image/png'] ? '(a chart) ' : ''}${v.slice(0, 600)}`; })).join('\n').slice(0, 6000) };
}

// ---------- the screen ----------
export async function viewMajor(main, arg, A) {
  const { $, $$, I, esc, md, S } = A, my = S.seq, M = MAJORS[+arg - 1]; if (!M) return A.notFound(main);
  const n = M.n; main.innerHTML = '<div class="skeleton" style="height:120px;margin-bottom:20px"></div><div class="skeleton" style="height:420px"></div>';
  await A.loadCode([ref(n)]).catch(() => {}); if (A.gone(my)) return;
  const st = { answers: {}, done: {}, chat: {}, code: '', report: {}, reviews: [], ...read(A, n) }; // everything the student did, saved to the account
  const save = () => { // the account keeps up to 100,000 characters per project: drop old notebook output first, and never save half a file
    let j = JSON.stringify(st); if (j.length > 99000) { st.codeOut = ''; j = JSON.stringify(st); }
    if (j.length > 99000) return A.toast('This project is too long to save. Shorten the code or the report.', 6000);
    A.putCode(ref(n), j);
  };
  document.title = `${M.title} · Alan Academy`; A.track('lesson_open', ref(n)); if (!S.progress.has(ref(n))) A.setProgress(ref(n), 'started');
  const D = () => DATA[M.data === 'own' ? st.data : M.data];
  const own = async () => { const r = await files().then((c) => c.match(`/f/${S.user.id}`)).catch(() => null); return r ? { name: decodeURIComponent(r.headers.get('X-Name')), text: await r.text() } : null; };
  const fileMap = async () => { if (M.data === 'own' && st.data === 'mine') { const f = await own(); if (!f) throw new Error('Your CSV file is not on this device. Choose it again under "Your problem and data".'); return { [f.name]: f.text }; } const d = D(); return d ? { [d.file]: await getData(d.file) } : {}; };
  const table = (d) => `<div class="callout case"><div class="eyebrow">The data</div><h3 class="h3" style="margin:8px 0 4px">${esc(d.title)}</h3><p class="small muted" style="margin:0 0 12px">File: <code>${d.file}</code>. Source: ${esc(d.by)}. <a href="/data/${d.file}" download>Download it</a></p><div class="tablewrap" style="margin:0"><table><thead><tr><th>Column</th><th>What it means</th></tr></thead><tbody>${d.cols.map(([c, t]) => `<tr><td><code>${c}</code></td><td>${esc(t)}</td></tr>`).join('')}</tbody></table></div></div>`;
  const must = (t) => (M.must ? `<h3>${t}</h3><ul>${M.must.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : '');
  const ta = (id, label, v, rows, hint = '') => `<label for="${id}" style="margin-top:var(--s4)">${label}</label>${hint ? `<p class="small muted" style="margin:0 0 6px">${hint}</p>` : ''}<textarea id="${id}" rows="${rows}">${esc(v || '')}</textarea>`;

  // Each part: {t: title, html, done()}
  const P = [{ t: 'The problem', done: () => !!st.done.intro, html: `<div class="prose">${md(M.brief)}${must(n === 5 ? 'Your report explains' : 'What you hand in')}</div>${M.kind !== 'final' && D() ? table(D()) : ''}<div class="row"><button class="btn line" id="remind">${I('clock', 16)}Remind me until it is finished</button></div>` }];
  if (M.kind === 'guided') M.steps.forEach((s, i) => P.push({ t: s.h, i, s, done: () => !!st.done[i], html: `<div class="prose">${md(s.md)}</div><div class="card" style="margin-top:var(--s5)"><div class="eyebrow">Your turn</div><div class="prose" style="font-size:1.02rem">${md(s.ask)}</div>
      ${s.code ? `${lab(`c${i}`, st.answers[i] ?? s.starter, 'project.py', A, 'Run and check')}<div class="row" style="margin-top:var(--s3)"><button class="btn line sm" data-sol="${i}" ${st.answers[`t${i}`] >= 2 ? '' : 'hidden'}>Show one solution</button></div>` : `<label class="sr" for="a${i}">Your answer</label><textarea id="a${i}" rows="6" placeholder="Think first, then write it in your own words">${esc(st.answers[i] || '')}</textarea><div class="row" style="margin-top:var(--s3)"><button class="btn" data-cmp="${i}">Compare with a worked answer</button></div>`}
      <div id="m${i}" ${st.done[i] ? '' : 'hidden'} class="callout ${s.code ? 'good' : 'case'}" style="margin:var(--s4) 0 0"><div class="eyebrow">${s.code ? 'What this tells you' : 'One good answer'}</div><div class="prose" style="font-size:1.02rem;margin-top:8px">${md(s.model)}</div></div></div>` }));
  if (M.kind === 'coached') M.steps.forEach((s, i) => P.push({ t: s.h, i, s, done: () => !!st.done[i], html: `<div class="card"><div class="eyebrow">Alan asks</div><p style="font-size:1.12rem;font-weight:500;margin:8px 0 0">${esc(s.q)}</p></div><div id="talk${i}" class="mtalk" aria-live="polite"></div>
      <label for="a${i}">Your answer</label><textarea id="a${i}" rows="5" placeholder="Write what you think. Any language is fine.">${esc(st.answers[i] || '')}</textarea><div class="row" style="margin-top:var(--s3)"><button class="btn" data-say="${i}">Answer Alan</button><button class="btn line" data-skip="${i}" hidden>Move on for now</button></div>
      <div style="margin-top:var(--s5)"><div class="eyebrow" style="margin-bottom:8px">${s.code ? 'Your code' : 'Try things on the data (optional)'}</div>${lab(`c${i}`, st.answers[`c${i}`] ?? (s.starter || 'import pandas as pd\ndf = pd.read_csv("ai_prices.csv")\nprint(df.sample(5, random_state=1))\n'), 'explore.py', A)}</div>` }));
  if (M.kind === 'final') P.push({ t: 'Your problem and data', done: () => !!(st.title && st.source && st.data), html: `<label for="ptitle">Title of your project</label><input id="ptitle" maxlength="160" value="${esc(st.title || '')}" placeholder="For example: When should the free clinic in Korangi open on Fridays?">
      ${ta('psource', 'Your question, and where the data comes from', st.source, 4, 'One question that can be answered with a number, who needs the answer, and the name or link of the source.')}
      <label for="pdata" style="margin-top:var(--s4)">Data file</label><select id="pdata"><option value="">Choose…</option><option value="mine" ${st.data === 'mine' ? 'selected' : ''}>My own CSV file</option>${Object.entries(DATA).map(([k, d]) => `<option value="${k}" ${st.data === k ? 'selected' : ''}>${esc(d.title)}</option>`).join('')}</select>
      <div id="mybox" ${st.data === 'mine' ? '' : 'hidden'} style="margin-top:var(--s3)"><label for="pfile">Choose the CSV, up to 10 MB</label><input id="pfile" type="file" accept=".csv,text/csv"><p class="small muted" id="pfinfo" style="margin:8px 0 0"></p><p class="small muted" style="margin:6px 0 0">The file stays on this device and is not uploaded. Do not use private data about real people.</p></div><div id="dinfo">${D() ? table(D()) : ''}</div>` });
  if (['build', 'final'].includes(M.kind)) P.push(
    { t: 'Your code', done: () => !!st.ran, html: `<div class="prose"><p>Write the whole analysis here. It runs from top to bottom each time. Charts made with matplotlib appear under the output.</p></div>${lab('work', st.code || `import pandas as pd\nimport matplotlib.pyplot as plt\n\ndf = pd.read_csv("${D()?.file || 'your_file.csv'}")\nprint(df.head())\n`, 'project.py', A)}` },
    { t: 'Your report', done: () => ['answer', 'data', 'found', 'limits'].every((k) => (st.report[k] || '').trim().length > 40), html: `<div class="prose"><p>Write for the person who decides, not for a programmer. Use the numbers your code printed.</p></div>${ta('ranswer', '1. The answer', st.report.answer, 5, 'Start with what they should do, and the main reason.')}${ta('rdata', '2. The data and what you did to it', st.report.data, 6, 'What you checked, what you changed, and why.')}${ta('rfound', '3. What you found', st.report.found, 7, 'The results, with numbers and what they are compared with.')}${ta('rlimits', '4. What could be wrong', st.report.limits, 5, 'How you tested your answer, and what the data cannot tell.')}` });
  if (M.kind === 'upload') P.push({ t: 'Upload your two files', done: () => !!(st.code && st.report.all), html: `<label for="ptitle">Title of your project</label><input id="ptitle" maxlength="160" value="${esc(st.title || '')}">
      <label for="frep" style="margin-top:var(--s4)">1. Your report (Word .docx)</label><input id="frep" type="file" accept=".docx,.txt,.md"><p class="small muted" id="irep" style="margin:6px 0 0">${st.report.all ? `Saved: ${esc(st.report.name)}, ${st.report.all.split(/\s+/).length} words` : ''}</p>
      <label for="fcode" style="margin-top:var(--s4)">2. Your code (.py or .ipynb)</label><input id="fcode" type="file" accept=".py,.ipynb"><p class="small muted" id="icode" style="margin:6px 0 0">${st.code ? `Saved: ${esc(st.codeName)}, ${st.code.split('\n').length} lines` : ''}</p>
      <label for="psource" style="margin-top:var(--s4)">Dataset: name and link</label><input id="psource" maxlength="400" value="${esc(st.source || '')}">
      <p class="small muted" style="margin-top:var(--s4)">Alan reads the text of the files. He cannot open pictures, so explain each chart in words. The text is sent to Groq, the AI service behind Alan. Leave out private information about real people.</p>` });
  if (RUBRIC[n]) P.push({ t: 'Submit and get your mark', done: () => isDone(A, n), html: `<div class="card"><div class="row between"><h3 class="h3" style="margin:0">Alan marks ${RUBRIC[n].length} points</h3><span class="pill accent">Target ${M.target} / 100</span></div><ul class="keypoints" style="margin-top:12px">${RUBRIC[n].map(([, t]) => `<li>${esc(t)}</li>`).join('')}</ul><div class="row" style="margin-top:var(--s4)"><button class="btn" id="submit">Submit to Alan</button><span class="small muted" id="substat" role="status"></span></div></div><div id="review" aria-live="polite"></div>` });

  const N = P.length, T = P.map((p) => p.t);
  main.innerHTML = `<div class="lesson-shell" style="--tc:var(--accent)">
    <aside class="outline"><a class="link small" href="#/course/pf" style="margin-bottom:16px">${I('arrowLeft', 16)}Python Foundations</a><div class="eyebrow" style="margin:18px 0 8px">In this project</div>${P.map((p, i) => `<a href="#/major/${n}" data-to="${i}"><span class="d"></span>${esc(p.t)}</a>`).join('')}</aside>
    <article class="article study"><div id="intro"><div class="row"><span class="pill accent">Major project ${n} of ${MAJORS.length}</span><span class="pill">${esc(M.tag)}</span><span class="pill good" id="donepill" ${isDone(A, n) ? '' : 'hidden'}>${I('check', 14)} Finished</span></div><h1 class="h1" style="margin-top:18px;font-size:clamp(2.2rem,4vw,3.3rem)">${esc(M.title)}</h1><p class="lede">${esc(M.blurb)}</p><div class="lesson-meta"><span>${I('clock', 16)} about ${M.hours} hours</span><span>${I('list', 16)} ${N} parts</span>${RUBRIC[n] ? `<span>${I('star', 16)} marked out of 100, target ${M.target}</span>` : ''}</div></div>
      <div class="stepper"><div class="row between small"><span id="stepname"></span><label class="sr" for="partsel">Go to part</label><select id="partsel" class="partsel">${T.map((t, i) => `<option value="${i}">Part ${i + 1} of ${N}: ${esc(t)}</option>`).join('')}</select><span class="muted" id="saved">Saved to your account</span></div><div class="segs" aria-hidden="true">${T.map(() => '<i></i>').join('')}</div></div>
      ${P.map((p, i) => `<section class="step" data-step="${i}" tabindex="-1" hidden><div class="prose"><h2><span class="sn">Part ${i + 1}</span>${esc(p.t)}</h2></div>${p.html}<nav class="step-nav" aria-label="Project parts">${i ? `<button class="btn line" data-go="${i - 1}">${I('arrowLeft', 16)}Back</button>` : '<span></span>'}${i < N - 1 ? `<button class="btn" data-go="${i + 1}">Next<span class="nt">: ${esc(T[i + 1])}</span>${I('arrow', 16)}</button>` : MAJORS[n] ? `<a class="btn line" href="#/major/${n + 1}">Project ${n + 1}: ${esc(MAJORS[n].title)}</a>` : ''}</nav></section>`).join('')}</article>
    <aside class="aside"><div class="card"><div class="eyebrow">Your progress</div><div class="num" id="readpct" style="margin:10px 0 6px"></div><div class="bar good static"><i id="readbar"></i></div><p class="muted small" style="margin:10px 0 0" id="readtxt"></p></div>${n === 5 || n === 4 ? '' : `<div class="card panel-dark" style="border:0"><div class="eyebrow">Stuck?</div><p style="margin:8px 0 14px;color:var(--night-muted);font-size:.92rem">Alan can see this part and your code. He gives hints, not answers.</p><button class="btn amber sm" id="askside">Ask Alan</button></div>`}</aside></div>`;
  let cur = Math.min(N - 1, st.at || 0);
  const paint = () => {
    const d = P.map((p) => p.done()), k = d.filter(Boolean).length, all = k === N;
    $$('.outline a[data-to]', main).forEach((a, i) => { a.classList.toggle('on', i === cur); a.classList.toggle('read', d[i]); }); $$('.segs i', main).forEach((e, i) => { e.className = i === cur ? 'on' : d[i] ? 'done' : ''; });
    const best = Math.max(0, ...st.reviews.map((r) => r.score));
    $('#readpct').innerHTML = RUBRIC[n] && st.reviews.length ? `${best}<small>/ 100</small>` : `${Math.round((k / N) * 100)}<small>%</small>`; $('#readbar').style.setProperty('--w', `${RUBRIC[n] && st.reviews.length ? best : (k / N) * 100}%`);
    $('#readtxt').textContent = RUBRIC[n] && st.reviews.length ? `Best mark. Target: ${M.target}` : `${k} of ${N} parts finished`;
    if (!RUBRIC[n] && all && !isDone(A, n)) finish(100);
  };
  const finish = async (mark) => { if (!(await A.setProgress(ref(n), 'completed', mark))) return; $('#donepill').hidden = false; A.confetti(); A.toast(nextMajor(A) ? 'Project finished. The next one is ready for you.' : 'All four Python projects are finished. You are ready for the next course.', 6000); syncReminder(A, true).catch(() => {}); };
  const go = (i, push = true) => {
    if (push && i !== cur) history.pushState({ part: i }, ''); else history.replaceState({ part: i }, '');
    cur = i; if (st.at !== i) { st.at = i; save(); } $$('.step', main).forEach((e) => { e.hidden = +e.dataset.step !== i; }); $('#intro').hidden = i > 0; $('#partsel').value = i; $('#stepname').textContent = `Part ${i + 1} of ${N} · ${T[i]}`; paint(); scrollTo({ top: 0 });
    A.setCtx(ref(n), `Project: ${M.title}`, () => `MAJOR PROJECT ${n}: ${M.title}\n${M.brief}\n\nThe student is on part ${i + 1}, "${T[i]}". This is a project that must be the student's own work: give one hint or ask one question at a time. Never write the code, the report or the answer for them.\n\n${P[i].s ? `TASK: ${P[i].s.ask || P[i].s.q}\n` : ''}${$$('textarea', $(`.step[data-step="${i}"]`)).map((x) => `THEIR WORK:\n${x.value}`).join('\n')}`.slice(0, 9000));
  };
  $$('[data-go]', main).forEach((b) => b.onclick = () => { if (cur === 0) { st.done.intro = 1; save(); } go(+b.dataset.go); });
  $$('.outline a[data-to]', main).forEach((a) => a.onclick = (e) => { e.preventDefault(); if (cur === 0) { st.done.intro = 1; save(); } go(+a.dataset.to); }); $('#partsel').onchange = (e) => go(+e.target.value);
  window.onpopstate = (e) => { if (Number.isInteger(e.state?.part) && location.hash === `#/major/${n}` && !A.gone(my)) go(e.state.part, false); };
  const ask = $('#askside'); if (ask) ask.onclick = () => A.openAlan();
  const rb = $('#remind'); rb.onclick = () => turnOn(A, rb); if (window.Notification?.permission === 'granted') { rb.textContent = 'Reminders are on'; rb.disabled = true; } if (n === 5) rb.hidden = true;
  const keep = (id, set) => { const e = $(`#${id}`); if (e) e.addEventListener('input', () => { set(e.value); save(); paint(); }); };
  // Run a code box. Returns the result, or null when it could not run.
  const run = async (id, code, tests) => { const b = $(`#${id}-run`), box = $(`#${id}-out`); A.busy(b, true); box.className = 'out'; let r = null; try { r = await runOn(await fileMap(), code, (s) => { box.textContent = s; }, tests); show(A, box, r); } catch (e) { box.className = 'out err'; box.textContent = e.message; } A.busy(b, false); return A.gone(my) ? null : r; };

  P.forEach((p) => { // guided and coached steps
    const { i, s } = p; if (!s) return; const ed = $(`#c${i}`), a = $(`#a${i}`); if (a) keep(`a${i}`, (v) => { st.answers[i] = v; });
    if (ed) { tabs(ed); keep(`c${i}`, (v) => { st.answers[M.kind === 'guided' ? i : `c${i}`] = v; }); }
    if (M.kind === 'guided') {
      if (a) $(`[data-cmp="${i}"]`).onclick = () => { if (a.value.trim().length < 40) return A.toast('Write your own answer first, at least a sentence or two. That is where the learning happens.'); st.done[i] = 1; save(); $(`#m${i}`).hidden = false; paint(); };
      if (ed) { const sol = $(`[data-sol="${i}"]`); sol.onclick = () => { ed.value = s.solution; st.answers[i] = ed.value; save(); A.toast('Read it line by line, then run it.'); };
        $(`#c${i}-run`).onclick = async () => { const r = await run(`c${i}`, ed.value, s.tests); if (!r) return; if (r.ok) { st.done[i] = 1; $(`#m${i}`).hidden = false; } else { st.answers[`t${i}`] = (st.answers[`t${i}`] || 0) + 1; sol.hidden = st.answers[`t${i}`] < 2; const m = r.out.match(/AssertionError: (.*)/s); if (m) $(`#c${i}-out`).textContent = `Not yet. ${m[1]}`; } save(); paint(); }; }
      return;
    }
    let last = null; ed && ($(`#c${i}-run`).onclick = async () => { last = await run(`c${i}`, ed.value) || last; });
    const talk = () => { const c = st.chat[i] || []; $(`#talk${i}`).innerHTML = c.map((m) => `<div class="${m.role === 'user' ? 'me' : 'al'}"><b>${m.role === 'user' ? 'You' : 'Alan'}</b><p>${esc(m.content)}</p></div>`).join('') + (st.done[i] ? `<div class="callout good" style="margin:0"><b>${I('check', 16)} Good thinking.</b> Go on to the next question.</div>` : ''); $(`[data-skip="${i}"]`).hidden = !!st.done[i] || c.filter((m) => m.role === 'user').length < 3; };
    talk(); $(`[data-skip="${i}"]`).onclick = () => { st.done[i] = 2; save(); talk(); go(cur + 1); };
    const say = $(`[data-say="${i}"]`); say.onclick = async () => {
      const v = a.value.trim(); if (v.length < 25) return A.toast('Say a little more: at least one full sentence.'); if (s.code && !last?.ok) return A.toast('Run your code first, and fix any error, so Alan can see the result.');
      const c = [...(st.chat[i] || []), { role: 'user', content: v.slice(0, 3000) }]; A.busy(say, true);
      try { const { data } = await A.alan('coach', '', { project: n, step: i, messages: c.slice(-7), earlier: M.steps.slice(0, i).map((x, k) => `${x.h}: ${(st.chat[k] || []).filter((m) => m.role === 'user').at(-1)?.content || '-'}`).join('\n'), ...(last ? { code: ed.value, output: last.out } : {}) });
        st.chat[i] = [...c, { role: 'assistant', content: data.reply }].slice(-12); if (data.ready) { st.done[i] = 1; } a.value = ''; st.answers[i] = ''; save(); if (A.gone(my)) return; talk(); paint(); $(`#talk${i}`).lastElementChild.scrollIntoView({ block: 'nearest' });
      } catch (e) { A.toast(e.message, 6000); } A.busy(say, false); };
  });
  // projects 3 to 5
  keep('ptitle', (v) => { st.title = v; }); keep('psource', (v) => { st.source = v; }); ['answer', 'data', 'found', 'limits'].forEach((k) => keep(`r${k}`, (v) => { st.report[k] = v; }));
  const work = $('#work'); if (work) { tabs(work); keep('work', (v) => { st.code = v; }); $('#work-run').onclick = async () => { const r = await run('work', work.value); if (r) { st.code = work.value; st.ran = r.ok; save(); paint(); } }; }
  const sel = $('#pdata'); if (sel) {
    const info = async () => { const f = await own(); $('#pfinfo').textContent = f ? `Ready: ${f.name}. Open it in your code with pd.read_csv("${f.name}")` : 'No file chosen yet.'; }; info();
    sel.onchange = () => { st.data = sel.value; save(); $('#mybox').hidden = st.data !== 'mine'; $('#dinfo').innerHTML = D() ? table(D()) : ''; paint(); };
    $('#pfile').onchange = async (e) => { const f = e.target.files[0]; if (!f) return; if (f.size > 10 * 1048576) return A.toast('The file is larger than 10 MB. Keep only the rows and columns you need.'); const name = f.name.replace(/[^\w.-]+/g, '_'); await (await files()).put(`/f/${S.user.id}`, new Response(await f.text(), { headers: { 'X-Name': encodeURIComponent(name) } })); info(); };
  }
  const up = (id, fn) => { const e = $(`#${id}`); if (e) e.onchange = async () => { const f = e.files[0]; if (!f) return; try { if (f.size > 25 * 1048576) throw new Error('The file is larger than 25 MB.'); await fn(f); save(); paint(); } catch (x) { e.value = ''; A.toast(x.message, 6000); } }; };
  up('frep', async (f) => { const t = await readReport(f); if (t.length < 300) throw new Error('There is almost no text in this report. If you wrote it as a picture, type it as text.'); st.report = { all: t.slice(0, 30000), name: f.name }; $('#irep').textContent = `Saved: ${f.name}, ${t.split(/\s+/).length} words`; });
  up('fcode', async (f) => { const c = await readCode(f); if (c.code.length < 60) throw new Error('There is almost no code in this file.'); st.code = c.code.slice(0, 40000); st.codeOut = c.output; st.codeName = f.name; $('#icode').textContent = `Saved: ${f.name}, ${c.code.split('\n').length} lines`; });

  const draw = () => {
    const box = $('#review'), r = st.reviews.at(-1); if (!box || !r) return; const ok = passed(n, r.score), L = { met: ['good', 'Met'], partly: ['accent', 'Partly'], missing: ['', 'Missing'] }, word = { yes: 'Yes, take it further', 'with changes': 'Yes, after some changes', no: 'Not in this form' };
    const rows = RUBRIC[n].map(([id, t]) => ({ t, ...r.points[id] })).sort((a, b) => ['missing', 'partly', 'met'].indexOf(a.level) - ['missing', 'partly', 'met'].indexOf(b.level));
    box.innerHTML = `<div class="result-card" style="margin-top:var(--s5)"><div class="eyebrow">Submission ${r.k} · ${new Date(r.t).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })}</div><div class="row between" style="margin-top:8px"><span class="num" style="font-size:3.4rem;color:var(--night-text)">${r.score}<small>/ 100</small></span><p style="flex:1 1 240px;margin:0;color:var(--night-muted)">${ok ? `You reached the target of ${M.target}. ${n === 4 ? 'This is a project you can show.' : 'Well done.'}` : `The target is ${M.target}, so ${M.target - r.score} marks to go. Fix the points below, then submit again. Do not leave it here: the last part is where you learn most.`}</p></div></div>
      ${r.pursue ? `<div class="grid g2" style="margin-top:var(--s4)"><div class="card"><div class="eyebrow">Is it worth pursuing?</div><h3 class="h3" style="margin:8px 0">${word[r.pursue]}</h3><p style="margin:0">${esc(r.pursue_why)}</p></div><div class="card"><div class="eyebrow">Work the files show</div><h3 class="h3" style="margin:8px 0">${{ strong: 'Strong', fair: 'Fair', low: 'Not enough yet' }[r.effort]}</h3><p style="margin:0">${esc(r.effort_why)}</p></div></div>` : ''}
      ${r.next.length ? `<div class="card" style="margin-top:var(--s4)"><div class="eyebrow">Do these first</div><ol style="margin:10px 0 0;padding-left:1.3em">${r.next.map((x) => `<li style="margin:6px 0">${esc(x)}</li>`).join('')}</ol></div>` : ''}
      ${r.mistakes.length ? `<div class="callout warn"><div class="eyebrow">Mistakes</div>${r.mistakes.map((m) => `<p style="margin:12px 0 0"><b>${esc(m.what)}</b>${m.where ? `<br><span class="small muted">Where: ${esc(m.where)}</span>` : ''}${m.fix ? `<br>Fix: ${esc(m.fix)}` : ''}</p>`).join('')}</div>` : ''}
      ${r.good.length ? `<div class="callout good"><div class="eyebrow">What works</div>${r.good.map((x) => `<p style="margin:8px 0 0">${esc(x)}</p>`).join('')}</div>` : ''}
      <h3 class="h2" style="margin-top:var(--s6)">Every point</h3>${rows.map((p) => `<div class="mpoint"><span class="pill ${L[p.level][0]}">${L[p.level][1]}</span><div><b>${esc(p.t)}</b><p>${esc(p.why)}</p>${p.fix ? `<p><b>To fix:</b> ${esc(p.fix)}</p>` : ''}</div></div>`).join('')}
      <p class="small muted" style="margin-top:var(--s4)">${st.reviews.length > 1 ? `Your marks so far: ${st.reviews.map((x) => x.score).join(', ')}. ` : ''}${r.small ? 'Marked by the smaller backup model because the main one is busy, so read it with care. ' : ''}Alan is an AI and can be wrong. If a point looks unfair, check it, and show your work to a teacher.</p>`;
  };
  draw();
  const sub = $('#submit'); if (sub) sub.onclick = async () => {
    const say = (t) => { const e = $('#substat'); if (e) e.textContent = t; }, miss = P.slice(1, -1).find((p) => !p.done() && p.t !== 'Your code'); if (miss) return A.toast(`Finish "${miss.t}" first.`);
    const report = n === 5 ? st.report.all : `THE ANSWER\n${st.report.answer}\n\nTHE DATA AND WHAT I DID TO IT\n${st.report.data}\n\nWHAT I FOUND\n${st.report.found}\n\nWHAT COULD BE WRONG\n${st.report.limits}`;
    const last = st.reviews.at(-1), sig = `${st.code}|${report}`; if (last?.sig === hash(sig)) return A.toast('Nothing has changed since your last submission. Fix something first.');
    A.busy(sub, true);
    try {
      let output = st.codeOut || '', charts = 0;
      if (n !== 5) { say('Running your code…'); const r = await run('work', work.value); if (!r) throw new Error('Your code could not run. Open "Your code" and try it there.'); st.ran = r.ok; if (!r.ok) throw new Error('Your code stops with an error. Fix it under "Your code", then submit again.'); output = r.out; charts = r.imgs.length; }
      say('Alan is reading every line. This takes up to a minute…');
      const { data } = await A.alan('review', '', { project: n, title: st.title, source: st.source, data: M.data === 'own' ? st.data : M.data, code: st.code, output, charts, report });
      st.reviews = [...st.reviews.map(({ score, t, k }) => ({ score, t, k, points: {}, mistakes: [], good: [], next: [] })).slice(-9), { ...data, t: Date.now(), k: (last?.k || 0) + 1, sig: hash(sig) }]; save();
      A.persist(() => A.sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: ref(n), kind: 'practice', score: data.score, total: 100, details: { major: n } }), 'your mark');
      if (A.gone(my)) return; draw(); paint(); say('');
      const best = Math.max(...st.reviews.map((r) => r.score));
      if (passed(n, data.score)) { if (!isDone(A, n) || data.score > (S.progress.get(ref(n))?.score || 0)) await finish(data.score); } else if (!isDone(A, n)) await A.setProgress(ref(n), 'started', best);
      paint(); $('#review').scrollIntoView({ behavior: 'smooth' });
    } catch (e) { say(''); A.toast(e.message, 7000); } A.busy(sub, false);
  };
  go(cur, false);
}
const hash = (s) => { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return h; };
