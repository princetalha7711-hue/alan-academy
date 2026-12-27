import { marked } from 'https://cdn.jsdelivr.net/npm/marked@18.0.10/lib/marked.esm.js';
import { createClient } from 'https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm';
import { COURSES, LEVELS, ALL_MODULES, moduleById, courseById } from '/content/courses.js';
import { LIBRARY, READ_ONLINE, BOOKS } from '/content/library.js';
import { PROJECTS } from '/content/projects/index.js';
import { MAJORS } from '/content/majors.js';
import { TIERS, tierOf, paperMap, paperById, UNIVERSITY } from '/content/research.js';
import { mountVisual } from '/js/visuals.js';
import { GLANCE } from '/content/glance.js';
import { icon } from '/js/icons.js';
import { SAFE_SVG } from '/js/svg.js';
import { mountAlan } from '/js/alanbody.js';
import { mathExtensions, loadMath } from '/js/math.js';
import { viewMajor, majorRows, homeCard, finishFirst, syncReminder, forgetFiles } from '/js/majors.js';

const CFG = window.ALAN_CONFIG || {};
const sb = createClient(CFG.supabaseUrl, CFG.supabaseAnonKey);
const EMAIL = (u) => `${u.toLowerCase()}@users.alan-academy.app`;
const DOMAINS = { 'data-analysis': 'Data analysis', 'data-science': 'Data science', 'machine-learning': 'Machine learning', 'deep-learning': 'Deep learning', 'ml-engineering': 'ML engineering', spark: 'Spark & big data', ai: 'AI & LLMs', medical: 'Data science in medicine', business: 'Data science in business' };
const S = { seq: 0, user: null, profile: null, progress: new Map(), ctx: { key: 'general', label: 'General', text: '' }, session: { start: Date.now(), lessons: new Set(), pages: [] } };
const WEEK_GOAL = 5 * 3600;
// Full lessons (built by course/build.py into preview/): the list of courses, read once.
let studyP; const studyMap = () => (studyP ||= fetch('/preview/courses.json').then((r) => { if (!r.ok) throw new Error('courses'); return r.json(); }).catch(() => { studyP = null; return {}; }));
const studyList = (F) => (F ? F.levels.flatMap((l) => l.lessons).filter((x) => x[3]) : []);
const studyDone = (slug) => S.progress.get(`study:${slug}`)?.status;
const PHOTO = new Set(["mle", "ml", "ai", "ds"]); // the owner's illustrations; dl and spark keep their drawn covers
const COVER = (id) => `/img/course-${id}.${PHOTO.has(id) ? "webp" : "svg"}`;

// ---------- helpers ----------
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
// Markdown from lessons and from Alan: raw HTML is escaped and only http(s) links/images survive.
marked.use({ renderer: {
  html: (t) => (/^<br\s*\/?>$/i.test((t.text ?? t).trim()) ? '<br>' : esc(t.text ?? t)), // models write <br> inside table cells
  link(t) { const href = /^https?:\/\//.test(t.href) ? t.href : '#'; return `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${this.parser.parseInline(t.tokens)}</a>`; },
  image: (t) => esc(t.text), // no remote images: AI text must not make the browser call other sites
} });
marked.use({ extensions: mathExtensions });
const md = (s) => marked.parse(String(s || ''));
const I = (n, s = 18) => icon(n, s);
const toast = (msg, ms = 3500) => { const t = document.createElement('div'); t.className = 'toast'; t.setAttribute('role', 'status'); t.textContent = msg; document.body.append(t); setTimeout(() => t.remove(), ms); };
const fmtMin = (sec) => (sec >= 3600 ? `${(sec / 3600).toFixed(1)} h` : `${Math.round(sec / 60)} min`);
const levelOf = () => S.profile?.level || 'beginner';
const gone = (my) => my !== S.seq; // a slow view never overwrites a newer one
// Native <dialog>: showModal() traps focus and makes the page behind inert; Escape closes it.
// Async buttons keep their size and show progress while the work runs (button to progress).
const busy = (b, on) => { if (!b) return; b.disabled = on; if (on) b.setAttribute('aria-busy', 'true'); else b.removeAttribute('aria-busy'); };
// Tab pill glide: a copy of the tab row, styled as selected, is clipped to the selected tab; the clip moves when the selection
// changes (clip-path, no layout work), so the pill slides and the label colour changes inside it in the same frame.
function glide(seg) {
  if (seg.dataset.glide) return; seg.dataset.glide = '1';
  const ghost = seg.cloneNode(true); ghost.className = 'seg-ghost'; ghost.removeAttribute('id'); ghost.removeAttribute('style'); ghost.setAttribute('aria-hidden', 'true'); ghost.inert = true;
  $$('*', ghost).forEach((e) => [...e.attributes].forEach((a) => { if (a.name === 'id' || a.name.startsWith('data-') || a.name.startsWith('aria-')) e.removeAttribute(a.name); })); seg.classList.add('glides'); seg.append(ghost);
  const place = (instant) => {
    const on = [...seg.children].find((b) => b !== ghost && b.classList.contains('on')); if (!on) return;
    const l = on.offsetLeft, r = seg.scrollWidth - l - on.offsetWidth, t = on.offsetTop, btm = ghost.offsetHeight - t - on.offsetHeight;
    if (instant) ghost.style.transition = 'none';
    ghost.style.width = `${seg.scrollWidth}px`;
    ghost.style.clipPath = `inset(${t}px ${r}px ${btm}px ${l}px round 999px)`;
    if (instant) requestAnimationFrame(() => { ghost.style.transition = ''; });
  };
  new MutationObserver(() => place(false)).observe(seg, { subtree: true, attributes: true, attributeFilter: ['class'] });
  new ResizeObserver(() => place(true)).observe(seg); place(true);
}
// Screen readers hear which filter or tab button is selected: aria-pressed (or aria-selected for role=tab) follows the "on" class.
const syncPressed = (b) => { if (b.closest('.seg-ghost')) return; b.setAttribute(b.getAttribute('role') === 'tab' ? 'aria-selected' : 'aria-pressed', b.classList.contains('on')); };
new MutationObserver((ms) => ms.forEach((m) => {
  if (m.type === 'attributes') { if (m.target.matches?.('.seg > button, .chips > button')) syncPressed(m.target); }
  else m.addedNodes.forEach((n) => n.querySelectorAll?.('.seg > button, .chips > button').forEach(syncPressed));
})).observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ['class'] });
// Skeleton handoff: when a view swaps its skeleton for real content, the content fades up in place instead of popping in.
function watchMain(main) {
  let hadSkel = false;
  new MutationObserver(() => {
    $$('.seg', main).forEach(glide);
    const sk = !!main.querySelector(':scope > .skeleton, :scope > div > .skeleton:first-child');
    if (hadSkel && !sk && !calm()) { main.classList.remove('handoff'); void main.offsetWidth; main.classList.add('handoff'); setTimeout(() => main.classList.remove('handoff'), 260); }
    hadSkel = sk;
  }).observe(main, { childList: true });
}
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
// from: the element that opened it. The card grows out of that element and shrinks back into it (unslop-motion rules 10-12, 15);
// on wide screens it is also pinned next to it, as a menu, instead of floating in the middle of the page.
function modal(html, wide = false, from = null) {
  const m = document.createElement('dialog'); m.className = 'sheet'; m.innerHTML = `<div class="card ${wide ? 'wide' : ''}">${html}</div>`;
  const shut = HTMLDialogElement.prototype.close.bind(m), card = m.firstElementChild;
  let leaving = false;
  m.close = () => {
    if (leaving) return;
    if (!from || calm() || !m.open) { if (m.open) shut(); m.remove(); return; }
    leaving = true; m.classList.add('out'); setTimeout(() => { if (m.open) shut(); m.remove(); }, 140);
  };
  m.addEventListener('cancel', (e) => { e.preventDefault(); m.close(); });
  m.addEventListener('click', (e) => { if (e.target === m) m.close(); });
  const t = m.querySelector('h1,h2,h3'); if (t) { t.id ||= `dlg${Date.now()}`; m.setAttribute('aria-labelledby', t.id); } else m.setAttribute('aria-label', 'Search');
  if (from) { m.classList.add('from'); if (innerWidth > 700) m.classList.add('anchored'); }
  document.body.append(m); m.showModal();
  if (from) {
    const t = from.getBoundingClientRect();
    if (m.classList.contains('anchored')) { // menu under its trigger, kept inside the window
      const w = card.offsetWidth, left = Math.min(Math.max(12, from.id === 'me' ? t.right - w : t.left), innerWidth - w - 12);
      card.style.left = `${left}px`; card.style.top = `${t.bottom + 8}px`;
    }
    const c = card.getBoundingClientRect();
    card.style.transformOrigin = `${Math.round(t.left + t.width / 2 - c.left)}px ${Math.round(t.top + t.height / 2 - c.top)}px`;
  }
  return m;
}
// Every database write goes through here: it runs the write, retries once, and says so when it failed.
let lastWarn = 0;
async function persist(make, what = 'your progress') {
  for (let i = 0; i < 2; i++) {
    try { const { error } = await make(); if (!error) return true; } catch { /* network */ }
    await new Promise((r) => setTimeout(r, 900));
  }
  if (Date.now() - lastWarn > 15000) { lastWarn = Date.now(); toast(`Couldn't save ${what}. Check your connection and try again.`, 6000); }
  return false;
}
// Student code lives in the account (user_code table) with a per-user copy in this browser.
const codeMem = new Map(), codeTimers = new Map();
const codeKey = (ref) => `code:${S.user?.id}:${ref}`;
// "dirty" marks code this browser has that the account does not have yet. It survives a reload or a closed tab.
const dirtyKey = (ref) => `dirty:${S.user?.id}:${ref}`, dirtyMem = new Set();
function dirtyRefs() { const p = dirtyKey(''), out = new Set(dirtyMem); try { Object.keys(localStorage).forEach((k) => { if (k.startsWith(p)) out.add(k.slice(p.length)); }); } catch { /* storage off */ } return out; }
async function saveCode(ref) {
  clearTimeout(codeTimers.get(ref)); const code = getCode(ref); if (code == null) return true;
  const ok = await persist(() => sb.from('user_code').upsert({ user_id: S.user.id, ref, code, updated_at: new Date().toISOString() }), 'your code');
  if (ok && getCode(ref) === code) { dirtyMem.delete(ref); try { localStorage.removeItem(dirtyKey(ref)); } catch { /* storage off */ } }
  return ok;
}
async function loadCode(refs) {
  const mine = dirtyRefs(); refs.filter((x) => mine.has(x)).forEach((x) => saveCode(x)); // unsaved work here is newer: keep it and send it
  const { data } = await sb.from('user_code').select('ref,code').in('ref', refs);
  (data || []).forEach((r) => { if (!mine.has(r.ref) && !dirtyMem.has(r.ref)) codeMem.set(r.ref, r.code); });
}
function getCode(ref) { if (codeMem.has(ref)) return codeMem.get(ref); try { return localStorage.getItem(codeKey(ref)); } catch { return null; } }
function putCode(ref, code) {
  codeMem.set(ref, code); dirtyMem.add(ref); try { localStorage.setItem(codeKey(ref), code); localStorage.setItem(dirtyKey(ref), '1'); } catch { /* storage full or off */ }
  clearTimeout(codeTimers.get(ref));
  codeTimers.set(ref, setTimeout(() => saveCode(ref), 1200));
}
function forgetLocalCode() { try { Object.keys(localStorage).filter((k) => /^(code:|dirty:|proj:|lab$)/.test(k)).forEach((k) => localStorage.removeItem(k)); } catch { /* ignore */ } }
async function signOut(force) {
  await flush();
  const saved = await Promise.all([...dirtyRefs()].map(saveCode));
  if (force !== true && saved.includes(false)) {
    const m = modal('<h2 class="h2">Some code is not saved yet</h2><p>Your latest code could not reach your account. Signing out removes it from this device.</p><div class="row"><button class="btn" id="sostay">Stay signed in</button><button class="btn line" id="sogo">Sign out and delete it</button></div>');
    $('#sostay', m).onclick = () => m.close(); $('#sogo', m).onclick = () => signOut(true); return;
  }
  forgetLocalCode(); await forgetFiles(); await sb.auth.signOut(); location.hash = '#/'; location.reload(); }
async function api(path, body) {
  const { data: { session } } = await sb.auth.getSession();
  const r = await fetch(`/api/${path}`, { method: body ? 'POST' : 'GET', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${session?.access_token || ''}` }, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({ error: `Server error (${r.status})` }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
// track: the course of the lesson on screen, so Alan picks books for it.
const trackOf = () => { const k = S.ctx?.key || ''; return k.startsWith('lesson:') ? moduleById(k.slice(7))?.course : k.startsWith('course:') ? k.slice(7) : undefined; };
const alan = (mode, context, extra = {}) => api('alan', { mode, context, level: levelOf(), track: trackOf(), ...extra });
function confetti() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const c = document.createElement('canvas'); c.className = 'celebrate'; c.width = innerWidth; c.height = innerHeight; document.body.append(c);
  const x = c.getContext('2d'), P = [...Array(90)].map(() => ({ x: innerWidth / 2, y: innerHeight * 0.6, vx: (Math.random() - 0.5) * 14, vy: -Math.random() * 14 - 4, c: ['#F2B23D', '#0D8A7E', '#0A1A33', '#2DD4BF'][Math.floor(Math.random() * 4)], r: Math.random() * 6 + 3 }));
  let f = 0; (function loop() { x.clearRect(0, 0, c.width, c.height); P.forEach((p) => { p.vy += 0.4; p.x += p.vx; p.y += p.vy; x.fillStyle = p.c; x.fillRect(p.x, p.y, p.r, p.r * 0.6); }); if (++f < 110) requestAnimationFrame(loop); else c.remove(); })();
}

// ---------- tracking ----------
// Every signal is a row in `events`. New trackers (e.g. webcam attention) only call track().
const T = { queue: [], lastActive: Date.now(), idle: false };
export function track(type, ref = null, data = {}) { T.queue.push({ type, ref, data }); }
async function flush(keepalive = false) {
  if (!T.queue.length || !S.user) return;
  const rows = T.queue.splice(0);
  const { data: { session } } = await sb.auth.getSession();
  if (!session) return;
  fetch(`${CFG.supabaseUrl}/rest/v1/events`, { method: 'POST', keepalive, headers: { apikey: CFG.supabaseAnonKey, Authorization: `Bearer ${session.access_token}`, 'Content-Type': 'application/json', Prefer: 'return=minimal' }, body: JSON.stringify(rows) })
    .catch(() => T.queue.unshift(...rows));
}
['pointermove', 'keydown', 'scroll', 'touchstart', 'wheel'].forEach((ev) => addEventListener(ev, () => { T.lastActive = Date.now(); if (T.idle) { T.idle = false; track('active', location.hash); } }, { passive: true, capture: true }));
setInterval(() => {
  if (!S.user) return;
  const active = document.visibilityState === 'visible' && Date.now() - T.lastActive < 60000;
  if (active) track('heartbeat', location.hash);
  else if (!T.idle && document.visibilityState === 'visible') { T.idle = true; track('idle', location.hash); toast('Still there? Your study timer is paused until you continue.'); }
  if (Date.now() - S.session.start > 25 * 60000 && !S.session.offered && (S.session.lessons.size || S.session.pages.length)) { S.session.offered = true; toast('25 minutes of focus. Open your account menu and choose "Finish session" for a quick quiz.', 7000); }
}, 30000);
setInterval(() => flush(), 30000);
addEventListener('pagehide', () => flush(true));

// ---------- data ----------
async function loadProfile() {
  const [{ data: p }, { data: pr }] = await Promise.all([
    sb.from('profiles').select('*').eq('id', S.user.id).single(),
    sb.from('progress').select('lesson_id,status,score,updated_at').eq('user_id', S.user.id),
  ]);
  S.profile = p; S.progress = new Map((pr || []).map((r) => [r.lesson_id, r]));
}
async function setProgress(lesson_id, status, score = null) {
  const prev = S.progress.get(lesson_id);
  if (prev?.status === 'completed' && status === 'started') return;
  const row = { user_id: S.user.id, lesson_id, status, score: score ?? prev?.score ?? null, updated_at: new Date().toISOString() };
  S.progress.set(lesson_id, row);
  const ok = await persist(() => sb.from('progress').upsert(row));
  if (!ok) { if (prev) S.progress.set(lesson_id, prev); else S.progress.delete(lesson_id); }
  return ok;
}
const courseProgress = (cid) => { const mods = ALL_MODULES.filter((m) => m.course === cid); const done = mods.filter((m) => S.progress.get(m.id)?.status === 'completed').length; return { done, total: mods.length, pct: Math.round((done / mods.length) * 100) }; };

// Long-form lessons (levels 1–2) live in one file per course and level, loaded on demand.
const longCache = new Map();
const longFile = (m) => `/content/long/${m.course}-l${m.level}.js`;
async function longLesson(m) {
  if (m.level > 2) return null;
  const f = longFile(m);
  if (!longCache.has(f)) longCache.set(f, import(f).then((x) => x.default).catch((e) => { longCache.delete(f); throw e; }));
  return (await longCache.get(f))[m.id] || null;
}
const isDeep = (m) => m.level <= 2;
const projCache = new Map();
const loadProject = (cid) => { if (!projCache.has(cid)) projCache.set(cid, import(`/content/projects/${cid}.js`).then((x) => x.default).catch(() => { projCache.delete(cid); return null; })); return projCache.get(cid); };

// ---------- public landing + auth ----------
function brand(dark) { return `<a class="brand" href="#/"><span class="mark">A</span>Alan Academy</a>`; }
function viewLanding(root) {
  document.body.classList.remove('authed');
  const counts = COURSES.map((c) => ALL_MODULES.filter((m) => m.course === c.id).length);
  const full = ALL_MODULES.filter(isDeep).length;
  // The hero is a working piece of lesson ml-1-3, with the same visual and quiz code students get.
  const taste = [{ q: 'A tree scores 100% on training data and 71% on test data. Which change is most likely to help?', options: ['Increase max_depth', 'Set min_samples_leaf to 20 or tune ccp_alpha', 'Switch from Gini to entropy', 'Standardise the features'], answer: 1, why: 'The gap says the tree memorised its training data. Larger leaves or pruning make it simpler.' }];
  root.innerHTML = `<header class="lp"><div class="wrap lp-top">${brand()}<nav aria-label="Page"><a href="#catalogue">Courses</a><a href="#how">How it works</a><a href="#alan">Alan</a><a href="#faq">Questions</a></nav><button class="btn line sm" data-auth="in">Sign in</button></div>
    <div class="wrap lp-grid"><div class="lp-pitch"><h1 class="display">Learn data science and AI by working through it.</h1>
      <p class="lede">Read a section, move the numbers, answer a question, then write the Python yourself. When you are stuck, Alan, the AI tutor, explains it another way.</p>
      <div class="row"><button class="btn" data-auth="up">Create a free account</button><a class="btn line" href="#how">How a lesson works</a></div>
      <p class="muted small">${COURSES.length} tracks, ${full} full lessons and ${PROJECTS.length} graded projects. No email and nothing to install.</p></div>
      <article class="lp-lesson" aria-labelledby="lpt"><p class="muted small">Try it now. From Machine Learning, lesson 3</p><h2 class="h2" id="lpt">When does a decision tree learn too much?</h2>
        <p>A tree asks a chain of yes or no questions. Allow more questions and it fits the training points better, until it starts memorising noise. Drag the slider and watch the borders.</p>
        <div class="visual" id="lpvis"></div><div id="lpq">${quizHTML(taste, 'lp')}</div></article></div></header>
  <section class="section" id="catalogue"><div class="wrap">
    <div class="split" style="margin-bottom:var(--s6)"><div><div class="eyebrow">The catalogue</div><h2 class="h1" style="margin-top:12px">Six tracks, one map from first data to production AI.</h2></div>
    <p class="lede" style="align-self:end">Each track has five levels. A lesson runs 25 to 45 minutes: intuition, a worked example by hand, the maths, real code, the mistakes practitioners make and a case study from medicine or business.</p></div>
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))">${COURSES.map((c, i) => `<a class="cover-card" href="#/" data-auth="up" style="--tc:var(--t-${c.id})"><div class="cover" style="background-image:url(${COVER(c.id)})"><span class="pill dark">5 levels · ${counts[i]} modules</span></div><div class="body"><h3 class="h2" style="margin:0;font-size:1.55rem">${esc(c.title)}</h3><p class="muted small" style="margin:0">${esc(c.blurb)}</p><div class="meta"><span>${I('book', 15)} ${ALL_MODULES.filter((m) => m.course === c.id && isDeep(m)).length} deep lessons</span><span>${I('award', 15)} Project</span></div></div></a>`).join('')}
      <a class="cover-card" href="#/" data-auth="up" style="background:var(--night);color:var(--night-text);border-color:var(--night-line)"><div class="cover" style="background-image:url(/img/projects.svg)"></div><div class="body"><h3 class="h2" style="margin:0;font-size:1.55rem;color:var(--night-text)">Guided projects</h3><p class="small" style="margin:0;color:var(--night-muted)">${PROJECTS.length} builds that mirror real jobs: semantic search, LLM evaluation, fraud, forecasting, recommenders, A/B tests, feature stores and more.</p><span class="link" style="color:var(--amber);margin-top:auto">See the projects ${I('arrow', 16)}</span></div></a></div></div></section>
  <section class="section" id="how" style="background:var(--surface);border-block:1px solid var(--line)"><div class="wrap">
    <div class="eyebrow">How a lesson works</div><h2 class="h1" style="margin:12px 0 var(--s6);max-width:28ch">Each lesson has reading, checks, code and a project.</h2>
    <div class="steps4">
      <div><span class="n">1</span>${I('book')}<h3 class="h3">Read deeply</h3><p class="muted small">Six to nine sections, figures drawn for the idea, a worked case from medicine or business, and the mistakes practitioners make.</p></div>
      <div><span class="n">2</span>${I('list')}<h3 class="h3">Check as you go</h3><p class="muted small">Short questions inside the text catch a misunderstanding before it compounds.</p></div>
      <div><span class="n">3</span>${I('code')}<h3 class="h3">Run real code</h3><p class="muted small">Python with NumPy, pandas and scikit-learn runs in the browser, graded by hidden tests.</p></div>
      <div><span class="n">4</span>${I('trophy')}<h3 class="h3">Build the project</h3><p class="muted small">Each track has a multi-step project you can put in a portfolio.</p></div></div></div></section>
  <section class="section" id="alan"><div class="wrap"><div class="panel-dark" id="alanband" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);min-height:420px">
    <div style="padding:var(--s7) var(--s6);display:flex;flex-direction:column;gap:16px;justify-content:center"><div class="eyebrow">Your tutor</div><h2 class="h1" style="color:var(--night-text)">Alan explains, then makes you think.</h2><p style="color:var(--night-muted);max-width:46ch">Ask about the paragraph you are reading, the error in your code or the paper open in the reader. Alan answers in steps, asks you a question back, and on exercises gives hints first, showing a full solution only when you ask for one.</p><div class="row"><span class="pill dark">Explains papers</span><span class="pill dark">Hints, not answers</span><span class="pill dark">Grades written work</span></div></div>
    <div style="padding:var(--s6);display:flex;flex-direction:column;justify-content:center;gap:14px;border-left:1px solid var(--night-line)" id="demo-chat"></div></div></div></section>
  <section class="section" id="faq" style="padding-top:0"><div class="wrap split"><div><div class="eyebrow">Questions</div><h2 class="h1" style="margin-top:12px">Before you start</h2></div><div class="faq">
    ${[['Do I need to install anything?', 'No. Lessons, the code lab and the PDF reader all run in the browser, and the app installs to a phone home screen.'], ['What level should I start at?', 'Foundations assumes school maths and no programming. If you already train models, start at Practitioner; each lesson lists its prerequisites.'], ['Where do the books and papers come from?', 'Openly licensed books and arXiv papers, stored with the app so they open in the reader. You can upload your own PDFs as well.'], ['Is my progress saved?', 'Yes. Lessons, quiz scores, reading position and study time are saved to your account and follow you between phone and laptop.'], ['How deep do the lessons go?', 'Levels 1 and 2 of every track are full chapters of 2,000 to 3,000 words, with figures, worked examples, code and a case study. They were written with AI assistance, and every code exercise is tested. Levels 3 to 5 are drafted by Alan when first opened. Nobody has reviewed those drafts, and each one says so.']].map(([q, a], i) => `<details ${i ? '' : 'open'}><summary>${q} ${I('plus')}</summary><p>${a}</p></details>`).join('')}
  </div></div></section>
  <footer class="site"><div class="wrap row between"><span>Alan Academy</span><span>Data Science, AI, Machine Learning, Deep Learning, ML Engineering and Apache Spark</span></div></footer>`;
  mountVisual($('#lpvis', root), 'tree'); bindQuiz($('#lpq', root), taste, 'lp');
  $$('.lp-top nav a, .lp-pitch a.btn', root).forEach((x) => x.onclick = (e) => { e.preventDefault(); document.getElementById(x.hash.slice(1))?.scrollIntoView(); });
  $$('[data-auth]', root).forEach((b) => b.onclick = (e) => { e.preventDefault(); authSheet(b.dataset.auth); });
  // A short scripted exchange plays when the Alan band scrolls into view.
  const chat = [['user', 'Why does a random forest overfit less than one deep tree?'], ['assistant', 'Start with what one deep tree gets wrong: it memorises noise, so its predictions swing when the data changes slightly. That swing is variance.'], ['assistant', 'A forest averages many trees, each trained on a bootstrap sample and a random subset of features, so their errors are only weakly correlated and partly cancel.'], ['assistant', '<span style="color:var(--amber)">Your turn: what happens to that benefit if every tree sees all the features?</span>']];
  const box = $('#demo-chat', root); let played = false;
  new IntersectionObserver(([e], o) => { if (!e.isIntersecting || played) return; played = true; o.disconnect(); chat.forEach(([r, t], i) => setTimeout(() => box.insertAdjacentHTML('beforeend', `<div class="msg ${r}" style="${r === 'user' ? 'align-self:flex-end' : 'color:var(--night-text)'}">${t}</div>`), 400 + i * 1100)); }, { threshold: 0.4 }).observe(box);
  if (location.hash === '#/login') authSheet('in'); else if (location.hash === '#/signup') authSheet('up');
}
function authSheet(start = 'in') {
  let mode = start; const picked = new Set(['data-science', 'machine-learning']);
  const m = modal(`<div class="row between"><a class="brand" href="#/" style="pointer-events:none"><span class="mark">A</span>Alan Academy</a><button class="btn ghost sm" data-x aria-label="Close">${I('close')}</button></div>
    <h2 class="h2" style="margin:22px 0 4px" id="ah">${mode === 'in' ? 'Welcome back' : 'Create your account'}</h2><p class="muted small" style="margin:0 0 14px">Username and password. No email needed.</p>
    <div class="seg" role="tablist"><button class="${mode === 'in' ? 'on' : ''}" data-m="in" role="tab">Sign in</button><button class="${mode === 'up' ? 'on' : ''}" data-m="up" role="tab">Create account</button></div>
    <form id="f" novalidate>
      <label for="u">Username</label><input id="u" autocomplete="username" required minlength="3" maxlength="24" placeholder="e.g. talha_ds">
      <div class="up" ${mode === 'up' ? '' : 'hidden'}><label for="n">Your name</label><input id="n" autocomplete="name" placeholder="What Alan should call you"></div>
      <label for="p">Password</label><input id="p" type="password" autocomplete="${mode === 'in' ? 'current-password' : 'new-password'}" required minlength="8" placeholder="At least 8 characters">
      <div class="up" ${mode === 'up' ? '' : 'hidden'}><label>What interests you? <span class="muted small">(personalises your articles)</span></label><div class="chips">${Object.entries(DOMAINS).map(([k, v]) => `<button type="button" data-d="${k}" class="${picked.has(k) ? 'on' : ''}">${v}</button>`).join('')}</div>
        <p class="small muted" style="margin-top:14px">Alan Academy records your study time, pages read and quiz results to show your progress. Your teacher sees a progress summary, never your chats with Alan. When you ask Alan something, the text you're looking at is sent to our AI provider (Groq) to write the answer. Nothing is sold.</p></div>
      <button class="btn" style="width:100%;margin-top:20px" id="go">${mode === 'in' ? 'Sign in' : 'Create account'}</button>
      <div class="err" id="err" role="alert"></div></form>`);
  $('[data-x]', m).onclick = () => m.close();
  $$('[data-m]', m).forEach((b) => b.onclick = () => { mode = b.dataset.m; $$('[data-m]', m).forEach((x) => x.classList.toggle('on', x === b)); $$('.up', m).forEach((x) => (x.hidden = mode === 'in')); $('#go', m).textContent = mode === 'in' ? 'Sign in' : 'Create account'; $('#ah', m).textContent = mode === 'in' ? 'Welcome back' : 'Create your account'; $('#p', m).autocomplete = mode === 'in' ? 'current-password' : 'new-password'; });
  $$('[data-d]', m).forEach((b) => b.onclick = () => { picked.has(b.dataset.d) ? picked.delete(b.dataset.d) : picked.add(b.dataset.d); b.classList.toggle('on'); });
  setTimeout(() => $('#u', m).focus(), 50);
  $('#f', m).onsubmit = async (e) => {
    e.preventDefault(); const err = $('#err', m), go = $('#go', m);
    const u = $('#u', m).value.trim().toLowerCase(), p = $('#p', m).value;
    if (!/^[a-z0-9_]{3,24}$/.test(u)) return (err.textContent = 'Username: 3 to 24 letters, numbers or underscores.');
    if (p.length < 8) return (err.textContent = 'Password must be at least 8 characters.');
    busy(go, true); err.textContent = '';
    try {
      if (mode === 'up') { const { error } = await sb.rpc('app_signup', { p_username: u, p_password: p, p_name: $('#n', m).value, p_interests: [...picked] }); if (error) throw error; }
      const { data, error } = await sb.auth.signInWithPassword({ email: EMAIL(u), password: p });
      if (error) throw new Error(error.message.includes('Invalid') ? 'Wrong username or password.' : error.message);
      S.user = data.user; await loadProfile(); m.close();
      $('#app').innerHTML = ''; if (location.hash === '#/home') route(); else location.hash = '#/home';
    } catch (ex) { err.textContent = ex.message; busy(go, false); }
  };
}

// ---------- shell ----------
const NAV = [['home', 'home', 'Home'], ['courses', 'courses', 'Courses'], ['projects', 'trophy', 'Projects'], ['library', 'library', 'Library'], ['news', 'insights', 'Insights'], ['lab', 'lab', 'Code Lab'], ['progress', 'progress', 'Progress']];
const TABS = [['home', 'home', 'Home'], ['courses', 'courses', 'Courses'], ['library', 'library', 'Library'], ['lab', 'lab', 'Lab'], ['me', 'profile', 'Me']];
const initials = () => (S.profile?.display_name || S.profile?.username || '?').split(/\s+/).map((w) => w[0]).join('').slice(0, 2).toUpperCase();
function shell(root) {
  if ($('#main', root)) return $('#main', root);
  document.body.classList.add('authed');
  root.innerHTML = `<div class="topnav"><div class="wrap">${brand()}<nav class="navlinks" aria-label="Main">${NAV.map(([r, , t]) => `<a href="#/${r}" data-r="${r}">${t}</a>`).join('')}</nav><div class="grow"></div>
      <button class="searchbtn" id="search" aria-label="Search">${I('search', 16)}<span class="lbl">Search lessons and papers</span><kbd>/</kbd></button><button class="avatar" id="me" aria-label="Account menu">${esc(initials())}</button></div></div>
    <div class="readprog" id="readprog"></div>
    <main id="main" class="app wrap" tabindex="-1"></main>
    <nav class="tabbar" aria-label="Main">${TABS.map(([r, i, t]) => `<a href="#/${r === 'me' ? 'profile' : r}" data-r="${r === 'me' ? 'profile' : r}">${I(i, 20)}${t}</a>`).join('')}</nav>
    <button class="alanfab" id="fab" aria-label="Ask Alan: choose how to talk to him"></button>
    <aside class="panel" id="panel" aria-label="Alan, your tutor"><header><span class="mark" style="width:34px;height:34px;border-radius:10px;background:var(--amber);color:var(--ink);display:grid;place-items:center;font:600 1rem var(--serif)">A</span><div class="who"><b>Alan</b><span class="small" style="color:var(--night-muted)">Your AI tutor</span></div><button class="btn sm ghost" id="pclose" aria-label="Close" style="color:var(--night-text)">${I('close')}</button></header>
      <div class="ctx" id="pctx"></div><div class="quick"><button data-q="explain">Explain this</button><button data-q="stuck">I'm stuck</button><button data-q="quiz">Quiz me</button></div>
      <div class="msgs" id="msgs" aria-live="polite"></div>
      <form id="pform"><label class="sr" for="pin">Message Alan</label><textarea id="pin" rows="1" placeholder="Ask Alan anything"></textarea><button class="send" aria-label="Send">${I('send', 20)}</button></form></aside>`;
  initPanel();
  $('#me').onclick = accountMenu; $('#search').onclick = searchSheet; watchMain($('#main', root));
  addEventListener('keydown', (e) => { if (e.key === '/' && !e.target.matches('input,textarea') && S.user) { e.preventDefault(); searchSheet(); } });
  addEventListener('scroll', () => { const h = document.documentElement, p = $('#readprog'); if (p) p.style.width = /^#\/(lesson|study|major)\//.test(location.hash) || location.hash.startsWith('#/project/') ? `${(h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100}%` : '0'; }, { passive: true });
  return $('#main', root);
}
function accountMenu() {
  const m = modal(`<div class="row between"><div><div class="eyebrow">Signed in as</div><h3 class="h2" style="margin:6px 0 0">${esc(S.profile.display_name || S.profile.username)}</h3><div class="muted small">@${esc(S.profile.username)}</div></div><span class="avatar" style="width:52px;height:52px;font-size:1rem">${esc(initials())}</span></div>
    <div style="margin-top:18px">${[['profile', 'profile', 'Profile and preferences'], ['progress', 'progress', 'My progress'], ['projects', 'trophy', 'Projects'], ['news', 'insights', 'Insights: articles and videos'], ['video', 'video', 'Video Lab'], ...(S.profile.role === 'admin' ? [['admin', 'school', 'School overview'], ['access', 'lock', 'Book access and requests']] : [])].map(([r, i, t]) => `<a class="list-row" href="#/${r}" data-close>${I(i)}<span class="grow t">${t}</span>${I('chevron')}</a>`).join('')}
    <button class="list-row" id="finish" style="width:100%;background:none;border-left:0;border-right:0;border-bottom:0;cursor:pointer;text-align:left">${I('list')}<span class="grow t">Finish session and take the quiz</span>${I('chevron')}</button>
    <button class="list-row" id="signout" style="width:100%;background:none;border-left:0;border-right:0;border-bottom:0;cursor:pointer;text-align:left">${I('logout')}<span class="grow t">Sign out</span></button></div>`, false, $('#me'));
  $$('[data-close]', m).forEach((a) => a.onclick = () => m.close());
  $('#finish', m).onclick = () => { m.close(); sessionQuiz(); };
  $('#signout', m).onclick = signOut;
}
// Book access. Shared books are "open" (free editions) or "restricted" (commercial): a restricted book is listed and
// searchable for everyone, but opens only for its uploader, admins and the people an admin allowed (book_grants).
// Students ask through requestSheet(); the admin answers on #/access with an optional note the student sees.
async function loadAccess() {
  const [{ data: g }, { data: r }] = await Promise.all([sb.from('book_grants').select('item_id').eq('user_id', S.user.id), sb.from('book_requests').select('*').eq('user_id', S.user.id).order('created_at', { ascending: false })]);
  return { grants: new Set((g || []).map((x) => x.item_id)), reqs: r || [] };
}
const canRead = (u, acc) => u.owner === S.user.id || S.profile.role === 'admin' || u.access !== 'restricted' || acc.grants.has(u.id);
const reqState = (u, acc) => acc.reqs.find((r) => r.item_id === u.id);
const shortDate = (d) => new Date(d).toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
function requestSheet(u, acc, after) {
  const last = reqState(u, acc);
  const pending = last?.status === 'pending';
  const answer = last && last.status !== 'pending' ? `<div class="callout ${last.status === 'approved' ? 'good' : ''}" style="margin:0"><b>${last.status === 'approved' ? 'Approved' : 'Declined'}</b> on ${shortDate(last.decided_at || last.created_at)}${last.note ? `<p style="margin:6px 0 0">“${esc(last.note)}”</p>` : ''}</div>` : '';
  const m = modal(`<h2 class="h2" style="margin-top:0">${I('lock', 20)} Ask to read this book</h2>
    <p style="margin:0 0 4px"><b>${esc(u.title)}</b></p>
    <p class="muted small" style="margin:0 0 var(--s4)">This is a commercial book in the school library. The head of school decides who may read it; once allowed, it opens here like any other book.</p>
    ${answer}
    ${pending ? `<p class="callout" style="margin:0">Request sent on ${shortDate(last.created_at)}. The answer, with any note, will show here and on the book.</p><div class="row" style="margin-top:var(--s4);justify-content:flex-end"><button class="btn line" data-close>Close</button></div>`
      : `<label class="small" for="rqm" style="display:block;margin:var(--s4) 0 6px">Why do you want to read it? <span class="muted">(optional)</span></label><textarea id="rqm" rows="3" maxlength="500" placeholder="For example: I'm on the Deep Learning track and want chapter 10 for the RNN lesson."></textarea>
      <p class="small" id="rqerr" role="alert" style="color:var(--bad);min-height:1em;margin:6px 0 0"></p>
      <div class="row" style="margin-top:var(--s3);justify-content:flex-end;gap:8px"><button class="btn line" data-close>Cancel</button><button class="btn" id="rqgo">${I('send', 16)}${last ? 'Ask again' : 'Send request'}</button></div>`}`);
  $$('[data-close]', m).forEach((b) => b.onclick = () => m.close());
  const go = $('#rqgo', m); if (!go) return;
  go.onclick = async () => {
    busy(go, true);
    const { data, error } = await sb.from('book_requests').insert({ item_id: u.id, user_id: S.user.id, message: $('#rqm', m).value.trim().slice(0, 500) || null }).select().single();
    busy(go, false);
    if (error) { $('#rqerr', m).textContent = /duplicate|unique/i.test(error.message) ? 'You already asked for this book; wait for the answer.' : `Not sent: ${error.message}`; return; }
    acc.reqs.unshift(data); m.close(); toast('Request sent to the head of school.'); after?.();
  };
}
// Book identity: "Title — authors (edition)" → normalised full title, plus the main title before ':' when it is long enough to be specific.
const bkeys = (t) => { const k = t.split(' — ')[0].toLowerCase().replace(/\([^)]*\)/g, ' ').replace(/[^a-z0-9:]+/g, ' ').trim(); const full = k.replace(/[\s:]+/g, ' ').trim(), head = k.split(':')[0].trim(); return head !== full && head.split(' ').length >= 4 ? [full, head] : [full]; };
const notUploaded = (ups) => { const keys = new Set((ups || []).filter((u) => u.is_public).flatMap((u) => bkeys(u.title))); return (b) => !bkeys(b.title).some((k) => keys.has(k)); };
const flat = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, ' ');
async function searchSheet(e) {
  const from = e instanceof Event ? e.currentTarget : null; // the / key opens search at once, with no animation
  const m = modal(`<label for="q" class="sr">Search</label><div class="row" style="gap:10px">${I('search')}<input id="q" placeholder="Search lessons, books, projects and papers" style="flex:1;border:0;box-shadow:none;font-size:1.1rem;padding:6px 0"></div><div id="qr" style="margin-top:12px;max-height:60vh;overflow:auto"></div>`, true, from);
  const [{ data: ups }, full] = await Promise.all([sb.from('library_items').select('id,title,kind,course,level,is_public'), studyMap()]);
  const items = [...MAJORS.map((x) => ({ t: x.title, s: `Major project ${x.n} · Python Foundations · ${x.blurb}`, h: `#/major/${x.n}`, i: 'trophy' })), ...Object.values(full).flatMap((F) => studyList(F).map((x) => ({ t: x[1], s: `Full lesson · ${F.name}`, h: `#/study/${x[2]}`, i: 'book' }))), ...(ups || []).map((u) => ({ t: u.title, s: `${u.is_public ? 'School library' : 'My shelf'} · ${courseById(u.course)?.title || ''} · ${u.kind === 'article' ? 'notes' : u.kind}`, h: `#/read/up:${u.id}`, i: u.kind === 'book' ? 'book' : 'file' })), ...BOOKS.filter(notUploaded(ups)).map((b) => ({ t: b.title, s: `Book · ${b.by} · ${courseById(b.course)?.title || ''}`, h: b.access === 'free' && b.url ? b.url : '#/library/books', x: b.access === 'free' && b.url, i: 'book' })), ...ALL_MODULES.map((x) => ({ t: x.title, s: `${courseById(x.course).title} · Level ${x.level} · ${x.summary}`, h: `#/lesson/${x.id}`, i: 'book' })), ...PROJECTS.map((p) => ({ t: p.title, s: `Project · ${p.level} · ${p.skills.slice(0, 4).join(', ')}`, h: `#/project/${p.slug}`, i: 'trophy' })), ...LIBRARY.map((b) => ({ t: b.title, s: `${b.authors} · ${b.year} · ${b.kind}`, h: `#/read/arxiv:${b.arxiv}`, i: b.kind === 'book' ? 'book' : 'file' }))];
  const draw = (q) => { const w = flat(q).split(' ').filter(Boolean); const r = items.filter((x) => { const h = flat(`${x.t} ${x.s}`); return w.every((k) => h.includes(k)); }).slice(0, 40); $('#qr', m).innerHTML = r.map((x) => `<a class="list-row" href="${esc(x.h)}"${x.x ? ' target="_blank" rel="noopener"' : ''}>${I(x.i)}<div class="grow"><div class="t">${esc(x.t)}</div><div class="muted small">${esc(x.s.slice(0, 120))}</div></div></a>`).join('') || '<p class="muted">No matches.</p>'; $$('a', m).forEach((a) => a.onclick = () => m.close()); };
  $('#q', m).oninput = (e) => draw(e.target.value); draw(''); setTimeout(() => $('#q', m).focus(), 30);
}
function pagehead(eyebrow, title, sub = '', right = '') {
  return `<div class="pagehead"><div><div class="eyebrow">${eyebrow}</div><h1 class="h1">${title}</h1>${sub ? `<p class="muted" style="margin:0;max-width:70ch">${sub}</p>` : ''}</div>${right ? `<div class="row">${right}</div>` : ''}</div>`;
}

// ---------- Alan panel ----------
let chat = { id: null, key: null, messages: [] };
function setCtx(key, label, text, priv = null) { S.ctx = { key, label, text, priv }; const c = $('#pctx'); if (c) c.textContent = `Looking at: ${label}`; }
async function loadChat() {
  if (chat.key === S.ctx.key) return;
  chat = { id: null, key: S.ctx.key, messages: [] };
  const { data } = await sb.from('chats').select('id,messages').eq('user_id', S.user.id).eq('context', S.ctx.key).order('updated_at', { ascending: false }).limit(1);
  if (data?.[0]) chat = { id: data[0].id, key: S.ctx.key, messages: data[0].messages };
  await loadMath();
  drawChat();
}
function drawChat() {
  const box = $('#msgs'); if (!box) return;
  box.innerHTML = chat.messages.length ? chat.messages.map((m, i, all) => `<div class="msg ${m.role}${i === all.length - 1 ? ' new' : ''}">${m.role === 'user' ? esc(m.content) : md(m.content)}${m.sources?.length ? `<div class="srcs"><b>From the books</b>${m.sources.map((x) => `<a href="${esc(/^https?:\/\//.test(x.url) ? x.url : '#')}" target="_blank" rel="noopener noreferrer">${esc(x.title)}: ${esc(x.chapter)}${x.section && x.section !== x.chapter ? `, ${esc(x.section)}` : ''}</a>`).join('')}</div>` : ''}${m.note ? `<div class="srcs">${esc(m.note)}</div>` : ''}</div>`).join('')
    : `<div class="msg assistant"><p>Hello ${esc(S.profile?.display_name || '')}. I'm Alan. I can see what you're studying (${esc(S.ctx.label)}). Ask me to explain something, help when you're stuck, or quiz you.</p></div>`;
  box.scrollTop = box.scrollHeight;
}
async function ask(text, mode = 'chat') {
  const c = chat, key = S.ctx.key;
  // A private upload's text goes to the AI only after the student said yes for that document ("No, just let me read" holds everywhere).
  let said = null; try { said = S.ctx.priv && localStorage.getItem(S.ctx.priv); } catch {}
  const held = !!S.ctx.priv && said !== 'yes';
  const ctxText = held ? `The student is reading "${S.ctx.label}". They chose not to send this document's text to the AI, so answer from general knowledge and say you cannot see the page.` : typeof S.ctx.text === 'function' ? S.ctx.text() : S.ctx.text; // editors pass a function, so Alan gets the code as it is now
  c.messages.push({ role: 'user', content: text }); drawChat();
  const box = $('#msgs'); box.insertAdjacentHTML('beforeend', '<div class="msg assistant" id="typing"><span class="typing-dots"><i></i><i></i><i></i></span></div>'); box.scrollTop = box.scrollHeight;
  track('alan_ask', S.ctx.key, { mode });
  let failed = false;
  try { const r = await alan(mode, ctxText, { messages: c.messages.map(({ role, content }) => ({ role, content })) }); c.messages.push({ role: 'assistant', content: r.text, ...(r.sources?.length ? { sources: r.sources } : {}), ...(r.note ? { note: r.note } : {}) }); }
  catch (e) { failed = true; c.messages.push({ role: 'assistant', content: `Sorry, that didn't work: ${e.message}` }); }
  await loadMath();
  $('#typing')?.remove(); if (chat === c) drawChat();
  if (failed) return c.messages.at(-1).content; // don't store error messages as part of the conversation
  const row = { user_id: S.user.id, context: key, messages: c.messages.slice(-40), updated_at: new Date().toISOString() };
  if (c.creating) await c.creating;
  if (c.id) persist(() => sb.from('chats').update(row).eq('id', c.id), 'this chat');
  else { c.creating = sb.from('chats').insert(row).select('id').single().then(({ data }) => { c.id = data?.id; }); await c.creating; c.creating = null; }
  return c.messages.at(-1)?.content; // the voice conversation reads this answer aloud
}
export function openAlan(prefill, mode) { $('#panel').classList.add('open'); loadChat().then(() => { if (prefill) ask(prefill, mode); }); setTimeout(() => $('#pin')?.focus(), 300); }
function initPanel() {
  mountAlan({ fab: $('#fab'), openType: () => openAlan(), ask: async (t) => { await loadChat(); return ask(t); } }); $('#pclose').onclick = () => $('#panel').classList.remove('open');
  $('#pform').onsubmit = (e) => { e.preventDefault(); const v = $('#pin').value.trim(); if (!v) return; $('#pin').value = ''; ask(v); };
  $('#pin').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#pform').requestSubmit(); } };
  $$('[data-q]').forEach((b) => b.onclick = () => ask({ explain: 'Explain what I am looking at, simply, step by step.', stuck: "I'm stuck. Help me understand where I'm going wrong, hints first please.", quiz: 'Quiz me with 3 short questions on this, one at a time, and wait for my answers.' }[b.dataset.q], b.dataset.q === 'quiz' ? 'chat' : b.dataset.q));
}

// ---------- quizzes ----------
const KEYS = 'ABCDEFGH';
// Options are shuffled once per question, and the right answers are spread evenly over the
// positions (A, B, C, D in turn, in random order), so no single letter can pass a quiz.
const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
function mixAll(qs) {
  const k = Math.min(...qs.map((q) => q.options.length)), slots = shuffle([...Array(k).keys()]);
  qs.forEach((q, i) => {
    if (q._mixed) return;
    const target = slots[i % k], others = shuffle(q.options.map((_, j) => j).filter((j) => j !== q.answer));
    const order = [...others.slice(0, target), q.answer, ...others.slice(target)];
    q.options = order.map((j) => q.options[j]); q.answer = target; q._mixed = true;
  });
}
function quizHTML(qs, name) {
  if (qs.length) mixAll(qs);
  return qs.map((q, i) => `<div class="check" data-qi="${i}"><div class="eyebrow">${qs.length > 1 ? `Question ${i + 1} of ${qs.length}` : 'Check your understanding'}</div><div class="q">${esc(q.q)}</div><div class="opts">${q.options.map((o, j) => `<button class="opt" data-${name}="${i}:${j}"><span class="k">${KEYS[j]}</span><span>${esc(o)}</span></button>`).join('')}</div><div class="why" role="status"></div></div>`).join('');
}
function bindQuiz(root, qs, name, onDone) {
  const res = new Map(), picks = new Map();
  $$(`[data-${name}]`, root).forEach((b) => b.onclick = () => {
    const [i, j] = b.dataset[name].split(':').map(Number); if (res.has(i)) return;
    const q = qs[i], right = j === q.answer; res.set(i, right); picks.set(i, j);
    const box = b.closest('.check'); $$('.opt', box).forEach((o, k) => { o.disabled = true; if (k === q.answer) o.classList.add('right'); else if (k === j) o.classList.add('wrong'); });
    const w = $('.why', box); w.innerHTML = `<b>${right ? 'Right.' : 'Not quite.'}</b> ${esc(q.why || '')}`;
    if (res.size === qs.length) onDone?.([...res.values()].filter(Boolean).length, qs.length, picks);
  });
}
async function sessionQuiz() {
  const pool = [];
  for (const id of S.session.lessons) { const m = moduleById(id); const L = m && (await longLesson(m).catch(() => null)); (L?.quiz || []).forEach((q) => pool.push(q)); }
  const m = modal('<div class="eyebrow">This session</div><h2 class="h2">Session quiz</h2><p class="muted">Questions from what you studied.</p><div id="sq"><div class="skeleton"></div></div>', true);
  let qs = pool.sort(() => Math.random() - 0.5).slice(0, 4);
  const pageText = S.session.pages.slice(-4).map((p) => p.text).join('\n\n').slice(0, 9000);
  if (pageText) { try { const r = await alan('quiz', pageText, { n: 3 }); qs = qs.concat(r.data.questions || []); } catch { /* lesson questions still work */ } }
  if (!qs.length) { $('#sq', m).innerHTML = '<p class="empty">Study a lesson or read a few pages first, then finish your session for a quiz.</p>'; return; }
  $('#sq', m).innerHTML = quizHTML(qs, 'sq') + '<div id="sqres" style="margin-top:14px"></div>';
  bindQuiz(m, qs, 'sq', async (score, total) => {
    $('#sqres', m).innerHTML = `<div class="result-card row between"><span class="num" style="font-size:2.4rem">${score}<small>/ ${total}</small></span><button class="btn amber sm" id="sqclose">Done</button></div>`; $('#sqclose', m).onclick = () => m.close();
    await sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: 'session', kind: 'session', score, total, details: { lessons: [...S.session.lessons], pages: S.session.pages.map((p) => `${p.doc}#${p.page}`), minutes: Math.round((Date.now() - S.session.start) / 60000) } });
    S.session = { start: Date.now(), lessons: new Set(), pages: [] };
  });
}

// ---------- activity ----------
async function activity() {
  const { data } = await sb.rpc('my_activity', { p_days: 60, p_tz: Intl.DateTimeFormat().resolvedOptions().timeZone });
  const by = new Map((data || []).map((r) => [r.day, Number(r.seconds)]));
  const day = (d) => new Date(Date.now() - d * 864e5).toLocaleDateString('en-CA');
  let streak = 0; for (let d = by.has(day(0)) ? 0 : 1; by.has(day(d)); d++) streak++;
  const today = by.get(day(0)) || 0, week = [...Array(7)].reduce((s, _, d) => s + (by.get(day(d)) || 0), 0);
  const last14 = [...Array(14)].map((_, i) => ({ d: day(13 - i), v: by.get(day(13 - i)) || 0 }));
  return { by, streak, today, week, last14 };
}
const weekbars = (last14) => { const mx = Math.max(3600, ...last14.map((x) => x.v)); return last14.map((x, i) => `<i class="${x.v ? 'has' : ''} ${i === 13 ? 'today' : ''}" style="height:${Math.max(4, (x.v / mx) * 96)}px;--k:${i}" data-t="${x.d.slice(5)} · ${fmtMin(x.v)}"></i>`).join(''); };
const gauge = (pct) => `<div class="gauge"><svg viewBox="0 0 150 84" aria-hidden="true"><path d="M10 78 A65 65 0 0 1 140 78" fill="none" stroke="var(--sunken)" stroke-width="10" stroke-linecap="round"/><path class="arc" d="M10 78 A65 65 0 0 1 140 78" fill="none" stroke="var(--accent)" stroke-width="10" stroke-linecap="round" pathLength="100" stroke-dasharray="0 100" data-pct="${Math.min(100, pct)}"/></svg><div class="val"><span class="num" style="font-size:1.9rem">${Math.round(pct)}<small>%</small></span></div></div>`;
const fillGauges = (root) => $$('.arc', root).forEach((a) => requestAnimationFrame(() => a.setAttribute('stroke-dasharray', `${a.dataset.pct} 100`)));

// ---------- views ----------
async function viewHome(main) {
  setCtx('general', 'Dashboard', 'The student is on their dashboard.');
  const my = S.seq, py = await pythonStarted(); if (gone(my)) return;
  const started = [...S.progress.values()].filter((r) => r.status === 'started' && moduleById(r.lesson_id)).sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0];
  const cont = started ? moduleById(started.lesson_id) : ALL_MODULES.find((m) => isDeep(m) && !S.progress.has(m.id)) || ALL_MODULES[0];
  const cc = courseById(cont.course);
  const doneCount = [...S.progress.values()].filter((r) => r.status === 'completed' && moduleById(r.lesson_id)).length;
  const levelMods = ALL_MODULES.filter((m) => m.course === cont.course && m.level === cont.level);
  const lvlDone = levelMods.filter((m) => S.progress.get(m.id)?.status === 'completed').length;
  const tracks = [...COURSES].sort((a, b) => courseProgress(b.id).done - courseProgress(a.id).done || (S.progress.has(`${b.id}`) ? 1 : 0)).slice(0, 3);
  main.innerHTML = `${pagehead(new Date().toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' }), `${esc(cc.title)}, level ${cont.level}`, `${lvlDone} of ${levelMods.length} lessons done`)}${homeCard(MA, py)}
    <div class="grid two-col" style="grid-template-columns:minmax(0,2fr) minmax(0,1fr)" id="dashtop">
      <a class="card continue" href="#/lesson/${cont.id}" style="color:inherit;text-decoration:none"><div class="art" style="background-image:url(${COVER(cont.course)})"></div>
        <div class="txt"><div class="eyebrow">${started ? 'In progress' : 'Start here'}</div><h2 class="h1" style="margin:0">${esc(cont.title)}</h2><p class="muted small" style="margin:0">${esc(cont.summary)}</p>
          ${isDeep(cont) ? '' : '<span class="tag ai" style="align-self:flex-start">Unreviewed AI draft</span>'}
          <span class="btn" style="margin-top:auto;align-self:flex-start">${started ? 'Resume lesson' : 'Start lesson'} ${I('arrow')}</span></div></a>
      <div class="card" style="display:flex;flex-direction:column;gap:14px"><div class="row between"><div class="eyebrow">This week</div><span class="pill amber" id="streak">${I('flame', 14)}–</span></div>
        <div class="row" style="gap:20px;align-items:flex-end" id="gaugebox">${gauge(0)}<div><div class="num" id="weekh">0<small>h</small></div><div class="muted small">of a 5 h weekly goal</div></div></div>
        <div class="weekbars" id="weekbars" aria-label="Study time for the last 14 days"></div><div class="row between tiny muted"><span>Two weeks ago</span><span>Today</span></div></div></div>
    <div class="kv card flat" style="margin-top:var(--s5);grid-template-columns:repeat(4,minmax(0,1fr))" id="kpis">
      <div><div class="num">${doneCount}</div><div class="muted small">Lessons completed</div></div><div><div class="num" id="qavg">0<small>%</small></div><div class="muted small">Average quiz score</div></div>
      <div><div class="num" id="pages">0</div><div class="muted small">Pages read in the library</div></div><div><div class="num" id="passed">0</div><div class="muted small">Exercises passed</div></div></div>
    <div class="row between" style="margin:var(--s7) 0 var(--s4)"><h2 class="h2" style="margin:0">Your tracks</h2><a class="link small" href="#/courses">All courses ${I('arrow', 16)}</a></div>
    <div class="grid g3">${tracks.map((c) => { const p = courseProgress(c.id); return `<a class="cover-card" href="#/course/${c.id}" style="--tc:var(--t-${c.id})"><div class="cover" style="background-image:url(${COVER(c.id)});aspect-ratio:21/9"></div><div class="body"><div class="row between"><h3 class="h3" style="margin:0">${esc(c.title)}</h3><span class="muted small">${p.pct}%</span></div><div class="bar"><i style="--w:${p.pct}%"></i></div><p class="muted small" style="margin:0">${p.done} of ${p.total} modules</p></div></a>`; }).join('')}</div>
    <div class="grid g2" style="margin-top:var(--s7)">
      <div class="card"><div class="row between"><h3 class="h3" style="margin:0">Up next in ${esc(cc.title)} · Level ${cont.level}</h3><span class="muted small">${lvlDone} of ${levelMods.length} done</span></div><div style="margin-top:8px">${levelMods.map((m, i) => { const st = S.progress.get(m.id)?.status; return `<a class="list-row" href="#/lesson/${m.id}"><span class="ix ${st === 'completed' ? 'done' : st || ''}">${st === 'completed' ? I('check', 16) : i + 1}</span><div class="grow"><div class="t">${esc(m.title)}</div><div class="muted small">${st === 'started' ? 'In progress' : esc(m.summary.slice(0, 70))}</div></div>${I('chevron')}</a>`; }).join('')}</div></div>
      <div class="card" style="display:flex;flex-direction:column;gap:8px"><div class="row between"><h3 class="h3" style="margin:0">From the reading list</h3><a class="link small" href="#/library">Library</a></div><div id="reads"><div class="skeleton"></div></div>
        <a class="list-row" href="#/projects/${cont.course}" style="margin-top:auto">${I('trophy')}<div class="grow"><div class="t">${esc(cc.title)} projects</div><div class="muted small">Industry builds with graded tests</div></div>${I('chevron')}</a></div></div>`;
  const [act, { data: qa }, { data: rd }] = await Promise.all([activity(), sb.from('quiz_attempts').select('kind,score,total,ref').eq('user_id', S.user.id).limit(500), sb.from('reading').select('*').eq('user_id', S.user.id).order('updated_at', { ascending: false }).limit(20)]);
  if (gone(my)) return;
  $('#streak').innerHTML = `${I('flame', 14)}${act.streak}-day streak`;
  $('#gaugebox').firstElementChild.outerHTML = gauge((act.week / WEEK_GOAL) * 100);
  setCount('#weekh', (act.week / 3600).toFixed(1), 'h');
  $('#weekbars').innerHTML = weekbars(act.last14); requestAnimationFrame(() => $('#weekbars').classList.add('in'));
  const scored = (qa || []).filter((q) => q.total && q.kind !== 'practice');
  setCount('#qavg', scored.length ? Math.round((scored.reduce((s, q) => s + q.score / q.total, 0) / scored.length) * 100) : 0, '%');
  setCount('#pages', (rd || []).reduce((s, r) => s + (r.pages_read?.length || 0), 0));
  setCount('#passed', new Set((qa || []).filter((q) => q.kind === 'practice' && q.score > 0).map((q) => q.ref)).size);
  // Four zeros tell a new student nothing: say what will appear here instead.
  if (!doneCount && !(qa || []).length && !(rd || []).length) { $('#kpis').className = 'card flat'; $('#kpis').style.display = 'block'; $('#kpis').innerHTML = '<p style="margin:0"><b>No scores yet.</b> <span class="muted">Pass your first lesson quiz and your lessons, quiz average, pages and exercises appear here.</span></p>'; }
  fillGauges(main);
  const recent = (rd || []).slice(0, 3).map((r) => { const b = LIBRARY.find((x) => `arxiv:${x.arxiv}` === r.doc_id); return `<a class="list-row" href="#/read/${esc(r.doc_id)}"><span class="ix">${I('file', 16)}</span><div class="grow"><div class="t">${esc(b?.title || 'Uploaded document')}</div><div class="muted small">page ${r.page} of ${r.total_pages || '?'}</div></div>${I('chevron')}</a>`; });
  const recs = LIBRARY.filter((b) => b.course === cont.course && !(rd || []).some((r) => r.doc_id === `arxiv:${b.arxiv}`)).sort((a, b) => a.level - b.level).slice(0, 3 - recent.length).map((b) => `<a class="list-row" href="#/read/arxiv:${b.arxiv}"><span class="ix">${I(b.kind === 'book' ? 'book' : 'file', 16)}</span><div class="grow"><div class="t">${esc(b.title)}</div><div class="muted small">${esc(b.authors)} · ${b.year} · ${b.kind}</div></div>${I('chevron')}</a>`);
  $('#reads').innerHTML = [...recent, ...recs].join('') || '<p class="muted small">Your reading list appears here.</p>';
}
function setCount(sel, v, unit = '') { const el = $(sel); if (!el) return; el.innerHTML = `${Math.max(0, v)}${unit ? `<small>${unit}</small>` : ''}`; }

// Major projects of the Python course (js/majors.js). Reminders start once a student has opened a Python lesson or a project.
const MA = { S, $, $$, I, md, esc, busy, toast, modal, persist, sb, alan: (...a) => alan(...a), gone, track: (...a) => track(...a), confetti, getCode, putCode, loadCode, setProgress, setCtx, openAlan: (...a) => openAlan(...a), notFound: (m) => viewNotFound(m) };
const pythonStarted = async () => { const pf = new Set(studyList((await studyMap()).pf).map((x) => `study:${x[2]}`)); return [...S.progress.keys()].some((k) => k.startsWith('major:') || pf.has(k)); };
async function viewCourses(main) {
  const my = S.seq, pf = (await studyMap()).pf; if (gone(my)) return;
  setCtx('general', 'Course catalogue', 'The student is browsing the course catalogue: ' + COURSES.map((c) => c.title).join(', '));
  main.innerHTML = `${pagehead('Catalogue', 'Courses', 'Six tracks, each from Foundations to Master. New to the field? Start with Data Science & Analysis. Levels 1 and 2 are long-form chapters with figures, worked examples, code and case studies; levels 3 to 5 are drafted by Alan in the same format.')}
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr))">${pf ? `<a class="course-tile" href="#/course/pf"><span class="pill dark" style="position:absolute;top:18px;left:18px">Start here · ${studyList(pf).length} lessons</span><h2 class="h2" style="margin:0">${esc(pf.name)}</h2><p class="small" style="color:var(--night-muted);margin:6px 0 14px;max-width:40ch">${esc(pf.desc)}</p><span class="link small" style="color:var(--amber)">Open ${I('arrow', 16)}</span></a>` : ''}${COURSES.map((c) => { const p = courseProgress(c.id); return `<a class="course-tile" href="#/course/${c.id}" style="background-image:url(${COVER(c.id)});--tc:var(--t-${c.id})"><span class="pill dark" style="position:absolute;top:18px;left:18px">${ALL_MODULES.filter((m) => m.course === c.id).length} modules</span><h2 class="h2" style="margin:0">${esc(c.title)}</h2><p class="small" style="color:var(--night-muted);margin:6px 0 14px;max-width:40ch">${esc(c.blurb)}</p><div class="bar"><i style="--w:${p.pct}%"></i></div><div class="row between small" style="margin-top:8px;color:var(--night-muted)"><span>${p.done} of ${p.total} complete</span><span class="link" style="color:var(--amber)">Open ${I('arrow', 16)}</span></div></a>`; }).join('')}
    <a class="course-tile" href="#/projects" style="background-image:url(/img/projects.svg)"><h2 class="h2" style="margin:0">Guided projects</h2><p class="small" style="color:var(--night-muted);margin:6px 0 0">${PROJECTS.length} industry builds with graded tests.</p></a></div>`;
}

async function viewCourse(main, id) {
  const my = S.seq, F = (await studyMap())[id]; if (gone(my)) return;
  const old = courseById(id), c = old || (F && { id, title: F.name, blurb: F.desc, levels: [] }); if (!c) return viewNotFound(main);
  const full = studyList(F), fullDone = full.filter((x) => studyDone(x[2]) === 'completed').length, nextFull = full.find((x) => studyDone(x[2]) !== 'completed') || full[0];
  setCtx(`course:${id}`, c.title, `Course ${c.title}. Modules: ${ALL_MODULES.filter((m) => m.course === id).map((m) => `L${m.level} ${m.title}`).join('; ')}`);
  const reads = LIBRARY.filter((b) => b.course === id).sort((a, b) => a.level - b.level);
  const p = old ? courseProgress(id) : { done: fullDone, total: full.length, pct: Math.round((fullDone / full.length) * 100) };
  main.innerHTML = `<div class="course-hero panel-dark" style="--tc:var(--t-${id})"><div class="txt"><a class="link small" href="#/courses" style="color:var(--night-muted)">${I('arrowLeft', 16)} All courses</a><div class="eyebrow">Track · ${old ? 5 : F.levels.length} levels</div><h1 class="display" style="font-size:clamp(2.4rem,5vw,4rem);color:var(--night-text)">${esc(c.title)}</h1><p style="color:var(--night-muted);max-width:46ch;margin:0">${esc(c.blurb)}</p>
      <div class="row" style="margin-top:8px"><span class="num" style="font-size:2.6rem;color:var(--night-text)">${p.pct}<small>%</small></span><span class="small" style="color:var(--night-muted)">${p.done} of ${p.total} modules complete</span></div>
      <div class="row">${old ? `<a class="btn amber" href="#/lesson/${(ALL_MODULES.find((m) => m.course === id && S.progress.get(m.id)?.status !== 'completed') || ALL_MODULES.find((m) => m.course === id)).id}">Continue ${I('arrow')}</a><a class="btn line" style="color:var(--night-text);border-color:rgba(255,255,255,.3)" href="#/projects/${id}">${I('trophy')}Projects</a>` : ''}${nextFull ? `<a class="btn ${old ? 'line" style="color:var(--night-text);border-color:rgba(255,255,255,.3)' : 'amber'}" href="#/study/${nextFull[2]}">${fullDone ? 'Continue' : 'Start'} the full course ${old ? '' : I('arrow')}</a>` : ''}</div></div>
    <div class="art" ${old ? `style="background-image:url(${COVER(id)})"` : ''}></div></div>
    ${old && F ? `<div class="seg" id="edition" role="group" aria-label="Kind of lessons" style="margin-bottom:var(--s6)"><button class="on" data-ed="full" aria-pressed="true">Full course (${full.length} lessons ready)</button><button data-ed="short" aria-pressed="false">Short lessons (${p.total})</button></div>` : ''}
    ${F ? `<div data-edition="full">${F.levels.map((l, i) => `<details class="level" ${l.lessons.some((x) => x[3]) ? 'open' : ''}><summary><span class="lvn">${i + 1}</span><div><h2 class="h2" style="margin:0">${esc(l.name.replace(/^Level \d+ · /, ''))}</h2><div class="muted small">${l.lessons.length} lessons · ${esc(l.about)}</div></div>${I('chevronDown')}</summary>
      <div style="margin-top:var(--s4)">${l.lessons.map(([n, t, slug, ready]) => { const st = studyDone(slug); return `<${ready ? `a href="#/study/${slug}"` : 'div'} class="module-row"><span class="list-row" style="border:0;padding:0"><span class="ix ${st === 'completed' ? 'done' : st || ''}">${st === 'completed' ? I('check', 16) : n}</span></span><div><div class="t"${ready ? '' : ' style="color:var(--muted)"'}>${esc(t)}</div></div><span class="tag ${ready ? 'deep' : 'ai'}">${ready ? 'Full lesson' : 'Being written'}</span></${ready ? 'a' : 'div'}>`; }).join('')}</div></details>`).join('')}${id === 'pf' ? majorRows(MA) : ''}</div>` : ''}
    <div data-edition="short" ${F ? 'hidden' : ''}>${c.levels.map((mods, i) => `<details class="level" ${i < 2 ? 'open' : ''}><summary><span class="lvn">${i + 1}</span><div><h2 class="h2" style="margin:0">${LEVELS[i]}</h2><div class="muted small">${mods.length} modules · ${i < 2 ? 'long-form lessons' : 'drafted by Alan on first open'}</div></div>${I('chevronDown')}</summary>
      <div style="margin-top:var(--s4)">${mods.map((m, k) => { const st = S.progress.get(m.id)?.status; return `<a class="module-row" href="#/lesson/${m.id}"><span class="list-row" style="border:0;padding:0"><span class="ix ${st === 'completed' ? 'done' : st || ''}">${st === 'completed' ? I('check', 16) : k + 1}</span></span><div><div class="t">${esc(m.title)}</div><div class="muted small">${esc(m.summary)}</div></div><span class="tag ${i < 2 ? 'deep' : 'ai'}">${i < 2 ? 'Deep' : 'Alan draft'}</span></a>`; }).join('')}</div></details>`).join('')}</div>
    <div class="split" ${old ? '' : 'hidden'} style="margin-top:var(--s8)"><div><div class="eyebrow">Read alongside</div><h2 class="h1" style="margin-top:10px">Reading path</h2><p class="muted">Read in this order. Each one opens inside the app with page checks.</p></div>
      <div>${reads.map((b) => `<a class="list-row" href="#/read/arxiv:${b.arxiv}"><span class="ix">${b.level}</span><div class="grow"><div class="t">${esc(b.title)}</div><div class="muted small">${esc(b.authors)} · ${b.year} · ${b.kind}</div><div class="small" style="color:var(--ink-2)">${esc(b.why)}</div></div>${I('chevron')}</a>`).join('') || '<p class="muted">Coming soon.</p>'}</div></div>${(() => { const u = UNIVERSITY.filter((x) => x.course === id); return u.length ? `<div style="margin-top:var(--s8)"><div class="eyebrow">Free university courses</div><h2 class="h1" style="margin:10px 0 var(--s4)">Learn it the way top universities teach it</h2><div class="grid g2">${u.map(uniCard).join('')}</div></div>` : ''; })()}`;
  $$('#edition button').forEach((b) => b.onclick = () => { $$('#edition button').forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); }); $$('[data-edition]', main).forEach((e) => { e.hidden = e.dataset.edition !== b.dataset.ed; }); });
}

// A full lesson: the same screen as viewLesson. Its text, quick checks, practice, tests and project are run by the lesson
// engine (course/shared/lesson.js); this function draws the frame and keeps the outline, stepper, progress and Alan in step.
async function viewStudy(main, slug) {
  const my = S.seq;
  main.innerHTML = '<div class="skeleton" style="height:120px;margin-bottom:20px"></div><div class="skeleton" style="height:420px"></div>';
  const map = await studyMap(); if (gone(my)) return;
  const cid = Object.keys(map).find((k) => studyList(map[k]).some((x) => x[2] === slug)); if (!cid) return viewNotFound(main);
  const F = map[cid], all = studyList(F), at = all.findIndex((x) => x[2] === slug), [num, title] = all[at], next = all[at + 1];
  const level = F.levels.findIndex((l) => l.lessons.some((x) => x[2] === slug)) + 1;
  let page, code;
  try { const get = (u) => fetch(`/preview/${u}`).then((r) => { if (!r.ok) throw new Error(u); return r.text(); }); const [h, d, js] = await Promise.all([get(`${slug}.html`), get(`${slug}-data.js`), get('pf-lesson.js')]); page = new DOMParser().parseFromString(h, 'text/html'); code = `${d}\n${js}`; }
  catch { if (!gone(my)) { main.innerHTML = '<div class="empty"><h2 class="h2">This lesson didn\'t load</h2><p class="muted">Probably a network hiccup. Your progress is safe.</p><button class="btn" id="relesson">Try again</button></div>'; $('#relesson').onclick = () => route(); } return; }
  if (gone(my)) return;
  const secs = $$('section[data-title]', page), N = secs.length, T = secs.map((s) => s.dataset.title), id = `study:${slug}`;
  const meta = JSON.parse(code.match(/ LMETA=(\{.*\});/)[1]), [, time = '2 hours', lede] = meta.learn.match(/^About (.*?)(?: with practice)?\. (.*)$/s) || [, , meta.learn];
  const count = (sel) => $$(sel, page).length;
  document.title = `${title} · Alan Academy`; track('lesson_open', id); if (!S.progress.has(id)) setProgress(id, 'started');
  main.innerHTML = `<div class="lesson-shell" style="--tc:var(--t-${cid}, var(--accent))">
    <aside class="outline"><a class="link small" href="#/course/${cid}" style="margin-bottom:16px">${I('arrowLeft', 16)}${esc(F.name)} · Level ${level}</a><div class="eyebrow" style="margin:18px 0 8px">In this lesson</div>${secs.map((s, i) => `<a href="#/study/${slug}" data-to="${i}" data-sec="${s.id}"><span class="d"></span>${esc(T[i])}</a>`).join('')}</aside>
    <article class="article study" id="study">
      <div id="intro"><div class="row"><span class="pill accent">${esc(F.name)}</span><span class="pill">Level ${level} · Lesson ${num}</span>${studyDone(slug) === 'completed' ? `<span class="pill good">${I('check', 14)} Completed</span>` : ''}</div>
      <h1 class="h1" style="margin-top:18px;font-size:clamp(2.2rem,4vw,3.3rem)">${esc(title)}</h1><p class="lede">${esc(lede)}</p>
      <div class="lesson-meta"><span>${I('clock', 16)} about ${esc(time)} in ${N} parts</span><span>${I('list', 16)} ${meta.deep ? `${count('.quiz') ? `${count('.quiz')} checks and a topic test` : `${meta.subs.length} ${meta.subs.length > 1 ? 'tests' : 'test'}`}` : `${count('.quiz')} checks, ${meta.subs.length} tests, 2 exams`}</span><span>${I('code', 16)} ${meta.deep ? (count('.quiz') ? 'examples and written practice' : 'three projects') : 'practice and a graded project'}</span></div></div>
      <div class="stepper" id="stepper"><div class="row between small"><span id="stepname"></span><label class="sr" for="partsel">Go to part</label><select id="partsel" class="partsel">${T.map((t, i) => `<option value="${i}">Part ${i + 1} of ${N}: ${esc(t)}</option>`).join('')}</select><span class="pystat muted" id="pystat" role="status"><i></i><span>Python not started</span></span></div><div class="segs" aria-hidden="true">${T.map(() => '<i></i>').join('')}</div></div>
      ${secs.map((s) => s.outerHTML).join('')}
      <div class="row" id="nextlesson" hidden style="margin-top:var(--s5)">${next ? `<a class="btn" href="#/study/${next[2]}">Next lesson: ${esc(next[1])}${I('arrow', 16)}</a>` : `<a class="btn" href="#/course/${cid}">Back to the course</a>`}</div>
    </article>
    <aside class="aside"><div class="card"><div class="eyebrow">Your progress</div><div class="num" id="readpct" style="margin:10px 0 6px">0<small>%</small></div><div class="bar good static"><i id="readbar" style="--w:0%"></i></div><p class="muted small" style="margin:10px 0 0" id="readtxt"></p></div>
      <div class="card panel-dark" style="border:0"><div class="eyebrow">Stuck?</div><p style="margin:8px 0 14px;color:var(--night-muted);font-size:.92rem">Alan has read this lesson and can explain any paragraph a second way.</p><button class="btn amber sm" id="askside">Ask about this lesson</button></div></aside></div>`;
  const TEST = '.subtest,.exam';
  $$('#study .page').forEach((p) => { if (!$(`.drill,.project,${TEST}`, p)) p.insertAdjacentHTML('beforeend', '<div class="sec-actions"><button class="btn ghost sm">Explain this part another way</button></div>'); });
  const HOST = {
    show(sec, pg, si, pi, n) {
      $('#intro').hidden = si > 0 || pi > 0; $('#nextlesson').hidden = si < N - 1; $('#partsel').value = si;
      $('#stepname').textContent = `Part ${si + 1} of ${N} · ${T[si]}`;
      $$('.segs i', main).forEach((e, i) => { e.className = i < si ? 'done' : i === si ? 'on' : ''; });
      // Alan reads the page on screen, with the student's code. During a test he gets no questions, so he cannot answer them.
      setCtx(id, `Lesson: ${title}, part ${si + 1}`, () => { const box = $(TEST, pg); const t = box ? 'The student is on a graded test. Explain ideas from the lesson if asked, but never give answers to test questions.' : `${pg.innerText}${$$('textarea', pg).map((x) => `\n\nCODE BOX:\n${x.value}`).join('')}`; return `LESSON: ${title} (${F.name})\nPARTS: ${T.map((x, i) => `${i + 1}. ${x}`).join('; ')}\n\nThe student is on part ${si + 1}, "${T[si]}", page ${pi + 1} of ${n}. "This" or "here" means this page. Answer from it. Do not give the answer to a check question the student has not answered.\n\nTEXT OF THE PAGE:\n${t}`.slice(0, 9000); });
    },
    state(done, n, complete) {
      const pct = Math.round((n / N) * 100); $('#readpct').innerHTML = `${pct}<small>%</small>`; $('#readbar').style.setProperty('--w', `${pct}%`); $('#readtxt').textContent = `${n} of ${N} parts finished`;
      if (complete && studyDone(slug) !== 'completed') setProgress(id, 'completed', 100);
    },
  };
  new Function('HOST', code)(HOST); // same-origin files built with the app; the CSP already allows this for Python in the browser
  $('#partsel').onchange = (e) => HOST.go(+e.target.value);
  $('#askside').onclick = () => openAlan();
  $$('#study .sec-actions button').forEach((b) => b.onclick = () => openAlan('Explain this page in a different way, with a new analogy and a small numeric example.', 'explain'));
}

async function getLesson(m, my) {
  const L = await longLesson(m);
  if (L) return { L, kind: 'deep' };
  const { data } = await sb.from('generated_lessons').select('body').eq('lesson_id', m.id).maybeSingle();
  if (gone(my)) return null;
  if (data?.body?.compare) return { L: data.body, kind: 'draft' }; // drafts from before definitions and comparison tables are rewritten
  return { L: null, kind: 'draft' };
}

async function viewLesson(main, id) {
  const my = S.seq;
  const m = moduleById(id); if (!m) return viewNotFound(main);
  const c = courseById(m.course);
  main.innerHTML = `<div class="skeleton" style="height:120px;margin-bottom:20px"></div><div class="skeleton" style="height:420px"></div>`;
  let got;
  try { got = await getLesson(m, my); } catch {
    if (!gone(my)) main.innerHTML = `<div class="empty"><h2 class="h2">This lesson didn't load</h2><p class="muted">Probably a network hiccup. Your progress is safe.</p><button class="btn" id="relesson">Try again</button></div>`, $('#relesson').onclick = () => route();
    return;
  }
  if (!got || gone(my)) return;
  let { L, kind } = got;
  if (!L) {
    main.innerHTML = `<div class="card pad-lg empty panel-dark" id="drafting" style="color:var(--night-text)"><div class="eyebrow">Level ${m.level} · ${esc(c.title)}</div><h2 class="h2" style="color:var(--night-text);margin-top:10px">Alan is writing "${esc(m.title)}"</h2><p style="color:var(--night-muted)">A full chapter with figures, worked examples and a case study. This takes 30 to 60 seconds the first time, then it is saved for every student.</p><span class="typing-dots"><i></i><i></i><i></i></span></div>`;
    try {
      const r = await api('alan', { mode: 'lesson', lessonId: id });
      if (gone(my)) return; L = r.data;
    } catch (e) { if (gone(my)) return; $('#drafting').innerHTML = `<h2 class="h2" style="color:var(--night-text)">That didn't work</h2><p style="color:var(--night-muted)">${esc(e.message)}</p><button class="btn amber" data-reload>Try again</button>`; return; }
  }
  S.session.lessons.add(id); track('lesson_open', id); if (!S.progress.has(id)) setProgress(id, 'started');
  if (L.practice?.type === 'code') { await loadCode([id]).catch(() => {}); if (gone(my)) return; }
  [...L.quiz, ...L.sections.map((x) => x.check).filter(Boolean)].forEach((q) => { q._mixed = false; }); // new order on every visit and retry
  if (!isDeep(m)) { await loadMath(); if (gone(my)) return; }
  const done = S.progress.get(id)?.status === 'completed';
  const idx = ALL_MODULES.filter((x) => x.course === m.course && x.level === m.level).findIndex((x) => x.id === id) + 1;
  const checks = L.sections.filter((s) => s.check).length;
  const fig = (f, n) => (f && (kind === 'deep' || SAFE_SVG(f.svg)) ? `<figure class="figure">${f.svg}<figcaption><b>Figure ${n}.</b> ${esc(f.caption || '')}</figcaption></figure>` : '');
  let fn = 0;
  // One part on screen at a time: each section, then the applied material, practice and the quiz. A long page put students off.
  // Minutes per part: the lesson's own estimate, shared by word count, after 10 min practice and 5 min quiz.
  const words = (t) => String(t || '').split(/\s+/).length, W = L.sections.reduce((a, x) => a + words(x.md), 0) + words([L.caseStudy?.md, ...(L.mistakes || [])].join(' '));
  const mins = (t) => Math.max(1, Math.round((Math.max(10, (L.minutes || 30) - 15) * words(t)) / W));
  const steps = L.sections.map((s, i) => ({ k: `s${i}`, t: s.h, min: mins(s.md), html: `<section id="s${i}" data-i="${i}" class="prose"><h2><span class="sn">Part ${i + 1}</span>${esc(s.h)}</h2>${md(s.md)}${s.figure ? fig(s.figure, ++fn) : ''}${i === (L.visualAt ?? 0) && L.visual ? '<div class="visual" id="vis" aria-label="Interactive visual"><div class="eyebrow" style="color:var(--night-muted);margin-bottom:12px">Interactive · try the controls</div></div>' : ''}${s.check ? quizHTML([s.check], `c${i}`) : ''}<div class="sec-actions"><button class="btn ghost sm" data-ex="${i}">Explain this part another way</button></div></section>` }));
  // "At a glance" opens every lesson: the definition, key terms, the comparison students most often need, and the key points.
  const G = { ...L, ...(GLANCE[id] || {}) };
  if (G.definition || G.compare) steps.unshift({ k: 'glance', t: 'At a glance', min: 2, html: `<section class="prose glance"><h2><span class="sn">Start here</span>At a glance</h2>
    ${G.definition ? `<div class="callout def"><div class="eyebrow">Definition</div><p style="margin:6px 0 0">${md(G.definition).replace(/^<p>|<\/p>\s*$/g, '')}</p></div>` : ''}
    ${G.terms?.length ? `<h3>Key terms</h3><dl class="terms">${G.terms.map(([t, d]) => `<dt>${esc(t)}</dt><dd>${md(d).replace(/^<p>|<\/p>\s*$/g, '')}</dd>`).join('')}</dl>` : ''}
    ${G.compare ? `<h3>${esc(G.compare.title || 'How they differ')}</h3><div class="tablewrap"><table class="${G.compare.head.length > 3 ? 'wide' : ''}"><thead><tr>${G.compare.head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${G.compare.rows.map((r) => `<tr>${r.map((x, j) => (j ? `<td>${esc(x)}</td>` : `<th scope="row">${esc(x)}</th>`)).join('')}</tr>`).join('')}</tbody></table></div>` : ''}
    ${L.keyPoints?.length ? `<h3>Main points</h3><ul class="keypoints">${L.keyPoints.map((k) => `<li>${esc(k)}</li>`).join('')}</ul>` : ''}</section>` });
  if (L.caseStudy || L.mistakes?.length || L.interview?.length) steps.push({ k: 'apply', t: L.caseStudy ? 'Case study and mistakes' : 'Common mistakes', min: mins([L.caseStudy?.md, ...(L.mistakes || [])].join(' ')), html: `<div class="prose">
        ${L.caseStudy ? `<div class="callout case" id="case"><div class="eyebrow">Case study${L.caseStudy.domain ? ` · ${esc(L.caseStudy.domain)}` : ''}</div><p class="small muted" style="margin:6px 0 0">An illustrative case: the organisation, people and numbers are invented to show how the method is used in practice.</p><h3 class="h3" style="margin:8px 0 12px">${esc(L.caseStudy.title)}</h3><div class="prose" style="font-size:1.05rem">${md(L.caseStudy.md)}</div></div>` : ''}
        ${L.mistakes?.length ? `<div class="callout warn" id="mistakes"><div class="eyebrow" style="color:var(--amber-ink)">Common mistakes</div><ul style="margin:10px 0 0">${L.mistakes.map((x) => `<li>${md(x).replace(/^<p>|<\/p>\s*$/g, '')}</li>`).join('')}</ul></div>` : ''}
        ${L.interview?.length ? `<h2 id="interview"><span class="sn">Prepare</span>Interview questions</h2><div class="interview">${L.interview.map((x) => `<details><summary><span>${esc(x.q)}</span>${I('plus')}</summary><div class="ans">${md(x.a)}</div></details>`).join('')}</div>` : ''}</div>` });
  steps.push({ k: 'practice', t: 'Practice', min: 10, html: `<h2 class="h2" id="practice">Practice</h2><div class="prose" style="font-size:1.05rem">${md(L.practice.prompt)}</div>
      ${L.practice.type === 'code' ? `<div class="lab"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>exercise.py<span style="margin-left:auto">Python in your browser · numpy, pandas, scikit-learn</span></div><label class="sr" for="code">Your code</label><textarea class="editor" id="code" spellcheck="false">${esc(L.practice.starter)}</textarea><div class="actions"><button class="btn amber sm" id="run">${I('play', 16)}Run tests</button><button class="btn sm" style="background:var(--night-2)" id="stuck">Ask Alan for a hint</button><button class="btn sm ghost" style="color:var(--night-muted)" id="reset">Reset code</button></div><div class="out" id="out" aria-live="polite">Output appears here. The first run loads Python, which takes a few seconds.</div></div>`
        : `<label for="ans">Your answer</label><textarea id="ans" rows="8" placeholder="Write your answer"></textarea>${L.practice.rubric?.length ? `<p class="small muted">Alan grades against: ${L.practice.rubric.map(esc).join('; ')}</p>` : ''}<div class="row" style="margin-top:10px"><button class="btn" id="grade">Grade with Alan</button></div><div id="gres" style="margin-top:10px"></div>`}` });
  steps.push({ k: 'quiz', t: 'Lesson quiz', min: 5, html: `<h2 class="h2" id="quiz">Lesson quiz</h2><p class="muted">Score 60% or more to complete the lesson.</p><div id="lq">${quizHTML(L.quiz, 'lq')}</div><div id="lqres" style="margin-top:12px"></div>
      ${L.reading?.length ? `<h2 class="h2" style="margin-top:var(--s7)">Further reading</h2><div class="reading-list">${L.reading.map((r) => `<div><b>${esc(r.title)}</b><span class="muted"> · ${esc(r.by || '')}</span><div class="small" style="color:var(--ink-2)">${esc(r.note || '')}</div></div>`).join('')}</div>` : ''}
      ${L.keyPoints?.length && !(GLANCE[id] || L.definition) ? `<div class="card kp-mobile" style="margin-top:var(--s6)"><div class="eyebrow" style="margin-bottom:12px">Key points</div><ul class="keypoints">${L.keyPoints.map((k) => `<li>${esc(k)}</li>`).join('')}</ul></div>` : ''}
      <div class="row" style="margin-top:var(--s6)">${nextLink(id)}</div>` });
  const N = steps.length;
  main.innerHTML = `<div class="lesson-shell" style="--tc:var(--t-${c.id})">
    <aside class="outline"><a class="link small" href="#/course/${c.id}" style="margin-bottom:16px">${I('arrowLeft', 16)}${esc(c.title)} · Level ${m.level}</a><div class="eyebrow" style="margin:18px 0 8px">In this lesson</div>${steps.map((x, i) => `<a href="#/lesson/${id}" data-to="${i}"><span class="d"></span>${esc(x.t)}</a>`).join('')}</aside>
    <article class="article">
      <div id="intro">
      <div class="row"><span class="pill accent">${esc(c.title)}</span><span class="pill">Level ${m.level} · Lesson ${idx}</span>${kind === 'draft' ? '<span class="pill amber">AI draft</span>' : ''}${done ? `<span class="pill good">${I('check', 14)} Completed</span>` : ''}</div>
      <h1 class="h1" style="margin-top:18px;font-size:clamp(2.2rem,4vw,3.3rem)">${esc(m.title)}</h1>
      <p class="lede">${esc(m.summary)}</p>
      <div class="lesson-meta"><span>${I('clock', 16)} ${L.minutes || 20} min in ${N} parts</span><span>${I('list', 16)} ${checks} checks</span><span>${I('code', 16)} ${L.practice?.type === 'code' ? 'graded code exercise' : 'written exercise'}</span>${L.prerequisites?.length ? `<span>${I('star', 16)} Before this: ${L.prerequisites.map((p) => moduleById(p)).filter(Boolean).map((p) => `<a href="#/lesson/${p.id}">${esc(p.title)}</a>`).join(', ')}</span>` : ''}</div>
      ${kind === 'draft' ? '<div class="callout warn" role="note" style="margin:0 0 var(--s5)"><b>Unreviewed AI draft.</b> Alan wrote this lesson and no person has checked it. Worked examples and figures can be wrong, so test the numbers yourself.</div>' : ''}
      ${L.objectives?.length ? `<div class="objectives"><div class="eyebrow">By the end you can</div><ul>${L.objectives.map((o) => `<li>${I('check', 16)}<span>${esc(o)}</span></li>`).join('')}</ul></div>` : ''}
      </div>
      <div class="stepper" id="stepper"><div class="row between small"><span id="stepname"></span><label class="sr" for="partsel">Go to part</label><select id="partsel" class="partsel">${steps.map((x, i) => `<option value="${i}">Part ${i + 1} of ${N}: ${esc(x.t)}</option>`).join('')}</select><span class="muted" id="steptime"></span></div><div class="segs" aria-hidden="true">${steps.map((_, i) => `<i data-seg="${i}"></i>`).join('')}</div></div>
      ${steps.map((x, i) => `<div class="step" data-step="${i}" tabindex="-1" hidden>${x.html}<nav class="step-nav" aria-label="Lesson parts">${i ? `<button class="btn line" data-go="${i - 1}">${I('arrowLeft', 16)}Back</button>` : '<span></span>'}${i < N - 1 ? `<button class="btn" data-go="${i + 1}">Next<span class="nt">: ${esc(steps[i + 1].t)}</span>${I('arrow', 16)}</button>` : ''}</nav></div>`).join('')}
    </article>
    <aside class="aside"><div class="card"><div class="eyebrow">Your progress</div><div class="num" id="readpct" style="margin:10px 0 6px">0<small>%</small></div><div class="bar good static"><i id="readbar" style="--w:0%"></i></div><p class="muted small" style="margin:10px 0 0" id="readtxt">Part 1 of ${N}</p></div>
      ${L.keyPoints?.length && !(GLANCE[id] || L.definition) ? `<div class="card"><div class="eyebrow" style="margin-bottom:12px">Key points</div><ul class="keypoints">${L.keyPoints.map((k) => `<li>${esc(k)}</li>`).join('')}</ul></div>` : ''}
      <div class="card panel-dark" style="border:0"><div class="eyebrow">Stuck?</div><p style="margin:8px 0 14px;color:var(--night-muted);font-size:.92rem">Alan has read this lesson and can explain any paragraph a second way.</p><button class="btn amber sm" id="askside">Ask about this lesson</button></div></aside></div>`;
  const stepKey = `lstep:${S.user.id}:${id}`;
  const seenKey = `lseen:${S.user.id}:${id}`;
  const seen = new Set(); let cur = 0; try { cur = Math.min(N - 1, Math.max(0, +localStorage.getItem(stepKey) || 0)); JSON.parse(localStorage.getItem(seenKey) || '[]').forEach((x) => x < N && seen.add(x)); } catch {}
  // Browser Back moves one part back inside a lesson: every part change is a history entry with the part number in its state.
  const show = (n, scroll = true, push = true) => {
    if (push && n !== cur) history.pushState({ part: n }, ''); else history.replaceState({ part: n }, '');
    cur = n; seen.add(n); $('#readpct').innerHTML = `${Math.round((seen.size / N) * 100)}<small>%</small>`; $('#readbar').style.setProperty('--w', `${(seen.size / N) * 100}%`); $('#readtxt').textContent = `Part ${n + 1} of ${N} · ${seen.size} opened`;
    $$('.step', main).forEach((e) => { e.hidden = +e.dataset.step !== n; }); $('#intro').hidden = n > 0;
    $('#stepname').textContent = `Part ${n + 1} of ${N} · ${steps[n].t}`;
    const left = steps.slice(n).reduce((a, x) => a + x.min, 0); $('#steptime').textContent = `about ${left} min left`;
    $$('[data-seg]', main).forEach((e) => { e.className = +e.dataset.seg < n ? 'done' : +e.dataset.seg === n ? 'on' : ''; });
    $$('.outline a[data-to]').forEach((a) => { a.classList.toggle('on', +a.dataset.to === n); a.classList.toggle('read', seen.has(+a.dataset.to)); });
    try { localStorage.setItem(stepKey, n); localStorage.setItem(seenKey, JSON.stringify([...seen])); } catch {}
    if (S.ctx.key === `lesson:${id}`) lessonCtx();
    if (scroll) window.scrollTo({ top: Math.max(0, $('.article').getBoundingClientRect().top + scrollY - 96) });
    if (scroll) $(`.step[data-step="${n}"]`, main).focus({ preventScroll: true });
    if ($('#partsel')) $('#partsel').value = n;
  };
  $$('[data-go]', main).forEach((b) => b.onclick = () => show(+b.dataset.go));
  $$('.outline a[data-to]').forEach((a) => a.onclick = (e) => { e.preventDefault(); show(+a.dataset.to); });
  $('#partsel').onchange = (e) => show(+e.target.value);
  // Alan gets the outline and the full text of the part on screen only: the whole lesson cost the class's shared AI allowance
  // and buried the part the student meant ("this case study").
  const partText = (k) => {
    if (k.startsWith('s')) { const x = L.sections[+k.slice(1)]; return `${x.h}\n${x.md}${x.check ? `\n\nCHECK QUESTION: ${x.check.q}\nOptions: ${x.check.options.join(' | ')}` : ''}`; }
    if (k === 'glance') return [G.definition && `DEFINITION: ${G.definition}`, G.terms?.length && `KEY TERMS:\n${G.terms.map(([t, d]) => `- ${t}: ${d}`).join('\n')}`, G.compare && `${G.compare.title}:\n${[G.compare.head, ...G.compare.rows].map((r) => r.join(' | ')).join('\n')}`, L.keyPoints?.length && `MAIN POINTS:\n${L.keyPoints.map((x) => `- ${x}`).join('\n')}`].filter(Boolean).join('\n\n');
    if (k === 'apply') return [L.caseStudy && `CASE STUDY: ${L.caseStudy.title}\n${L.caseStudy.md}`, L.mistakes?.length && `COMMON MISTAKES:\n${L.mistakes.map((x) => `- ${x}`).join('\n')}`, L.interview?.length && `INTERVIEW QUESTIONS:\n${L.interview.map((x) => `Q: ${x.q}\nA: ${x.a}`).join('\n')}`].filter(Boolean).join('\n\n');
    if (k === 'practice') return `EXERCISE:\n${L.practice.prompt}${$('#code') ? `\n\nSTUDENT CODE:\n${$('#code').value}\n\nLAST OUTPUT:\n${S.lastRun?.out || '(not run yet)'}` : ''}${$('#ans')?.value ? `\n\nSTUDENT ANSWER:\n${$('#ans').value}` : ''}`;
    return `LESSON QUIZ:\n${L.quiz.map((q, i) => `${i + 1}. ${q.q}\n   Options: ${q.options.join(' | ')}`).join('\n')}\n(Do not give the answers to quiz questions the student has not answered yet.)`;
  };
  const lessonCtx = () => setCtx(`lesson:${id}`, `Lesson: ${m.title}, part ${cur + 1}`, () => `LESSON: ${m.title} (${c.title}, level ${m.level})\nPARTS: ${steps.map((x, i) => `${i + 1}. ${x.t}`).join('; ')}\n\nThe student is on part ${cur + 1}: "${steps[cur].t}". "This" or "here" means this part. Answer from it; if the question is about another part, say which one.\n\nTEXT OF PART ${cur + 1}:\n${partText(steps[cur].k)}`.slice(0, 9000));
  lessonCtx();
  for (let i = 0; i < cur; i++) seen.add(i);
  show(cur, false, false);
  window.onpopstate = (e) => { if (Number.isInteger(e.state?.part) && location.hash === `#/lesson/${id}` && !gone(my)) show(e.state.part, true, false); };
  if (L.visual) mountVisual($('#vis'), L.visual);
  L.sections.forEach((s, i) => s.check && bindQuiz(main, [s.check], `c${i}`, (sc) => track('section_check', id, { i, correct: sc === 1 })));
  $$('[data-ex]').forEach((b) => b.onclick = () => { const s = L.sections[+b.dataset.ex]; openAlan(`Explain "${s.h}" in a different way, with a new analogy and a small numeric example.`, 'explain'); });
  $('#askside').onclick = () => openAlan();
  // A section counts as read after 8 s at least half on screen; the outline follows the reader.
  const read = new Set(), timers = new Map();
  const io = new IntersectionObserver((es) => es.forEach((e) => { const i = e.target.dataset.i; if (e.isIntersecting) timers.set(i, setTimeout(() => { read.add(i); track('section_read', id, { i: +i }); $(`[data-to="${i}"]`)?.classList.add('read'); io.unobserve(e.target); }, 8000)); else clearTimeout(timers.get(i)); }), { threshold: 0.5 });
  $$('section[data-i]').forEach((s) => io.observe(s));
  bindQuiz(main, L.quiz, 'lq', async (score, total, picks) => {
    const pct = Math.round((score / total) * 100);
    persist(() => sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: id, kind: 'lesson', score, total }), 'your quiz result');
    if (pct >= 60 && !(await setProgress(id, 'completed', pct))) { $('#lqres').innerHTML = `<div class="card"><b>${score} of ${total}: you passed</b>, but we couldn't save it. Check your connection, then press Save.<div class="row" style="margin-top:10px"><button class="btn sm" id="resave">Save</button></div></div>`; $('#resave').onclick = async () => { if (await setProgress(id, 'completed', pct)) { toast('Saved. Lesson complete.'); route(); } }; return; }
    if (pct >= 60) { $('#lqres').innerHTML = `<div class="result-card"><div class="eyebrow">Lesson complete</div><div class="row between" style="margin-top:8px"><span class="num" style="font-size:2.8rem;color:var(--night-text)">${score}<small>/ ${total}</small></span><div class="row">${nextLink(id, true)}</div></div></div>`; }
    else $('#lqres').innerHTML = `<div class="card"><b>${score} of ${total}.</b> Review the sections and try again; 60% completes the lesson.<div class="row" style="margin-top:10px"><button class="btn sm" id="retryq">Retry quiz</button><button class="btn sm line" id="whywrong">Ask Alan about my mistakes</button></div></div>`;
    $('#retryq')?.addEventListener('click', () => route());
    const wrong = [...picks].filter(([i, j]) => j !== L.quiz[i].answer).map(([i, j]) => `- ${L.quiz[i].q}\n  I chose: ${L.quiz[i].options[j]}\n  Correct: ${L.quiz[i].options[L.quiz[i].answer]}`).join('\n');
    $('#whywrong')?.addEventListener('click', () => openAlan(`I got these quiz questions wrong:\n${wrong}\nWhat did I misunderstand in each, and which part of the lesson should I reread?`));
  });
  if (L.practice.type === 'code') bindCode({ code: $('#code'), run: $('#run'), out: $('#out'), reset: $('#reset'), stuck: $('#stuck'), starter: L.practice.starter, build: (v) => `${L.practice.setup || ''}\n${v}\n${L.practice.tests}`, ref: id });
  else $('#grade').onclick = async () => {
    const a = $('#ans').value.trim(); if (a.length < 20) return toast('Write a bit more first, at least a couple of sentences.');
    busy($('#grade'), true); $('#gres').innerHTML = '<div class="skeleton" style="min-height:60px"></div>';
    try { const r = await alan('grade', `QUESTION:\n${L.practice.prompt}\n${L.practice.rubric ? `\nRUBRIC:\n- ${L.practice.rubric.join('\n- ')}\n` : ''}\nLESSON:\n${L.sections.map((x) => `## ${x.h}\n${x.md}`).join('\n\n').slice(0, 8000)}\n\nSTUDENT ANSWER:\n${a}`); const d = r.data; d.score = Math.max(0, Math.min(100, Math.round(Number(d.score)) || 0)); $('#gres').innerHTML = `<div class="result-card"><span class="num" style="font-size:2.4rem;color:var(--night-text)">${d.score}<small>/ 100</small></span><p style="margin-top:8px;color:var(--night-muted)">${esc(d.feedback)}</p></div>`; await sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: id, kind: 'practice', score: d.score, total: 100, details: { answer: a.slice(0, 4000) } }); }
    catch (e) { $('#gres').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    busy($('#grade'), false);
  };
}
function bindCode({ code, run, out, reset, stuck, starter, build, ref, ctx, onPass, key }) {
  code.onkeydown = (e) => { if (e.key === 'Tab') { e.preventDefault(); code.setRangeText('    ', code.selectionStart, code.selectionEnd, 'end'); } };
  const v = getCode(ref); if (v != null) code.value = v;
  code.oninput = () => putCode(ref, code.value);
  // Escape leaves the editor, so keyboard users are never trapped by the Tab-indents behaviour.
  code.addEventListener('keydown', (e) => { if (e.key === 'Escape') { code.blur(); run.focus(); } });
  reset.onclick = () => { code.value = starter; putCode(ref, starter); };
  run.onclick = async () => {
    const { runPython } = await import('/js/py.js');
    out.className = 'out'; busy(run, true);
    const MARK = '#@@student@@'; const before = build(MARK).split('\n').findIndex((l) => l.includes(MARK));
    const r = await runPython(build(code.value), { onStatus: (s) => (out.textContent = s), packages: true, timeout: 30000 });
    // Hidden setup code runs first; shift Python's line numbers back to the student's own lines.
    let txt = (r.out || '(no output)').replace(/line (\d+)/g, (x, n) => (+n > before ? `line ${n - before}` : x));
    if (!r.ok && /AssertionError\s*$/.test(txt.trim())) txt += '\n\nOne of the checks failed, so your result is not what the step asks for yet. Re-read the instructions, print your result, or ask Alan for a hint.';
    busy(run, false); out.textContent = txt; out.className = `out ${r.ok ? '' : 'err'}`;
    track('practice_run', ref, { ok: r.ok }); S.lastRun = { code: code.value, out: r.out };
    if (r.ok && /All tests passed/.test(r.out || '')) { toast('All tests passed.'); persist(() => sb.from('quiz_attempts').insert({ user_id: S.user.id, ref, kind: 'practice', score: 1, total: 1 }), 'your result'); onPass?.(); }
  };
  stuck.onclick = () => { if (ctx) { const [k, l] = ctx(''); setCtx(k, l, () => ctx(code.value)[2]); } openAlan("My code isn't working. What's wrong? Give me a hint first, not the full solution.", 'stuck'); };
}
function nextLink(id, dark = false) {
  const i = ALL_MODULES.findIndex((m) => m.id === id); const n = ALL_MODULES[i + 1]; const paper = LIBRARY.find((b) => b.after === id);
  return `${n && n.course === ALL_MODULES[i].course ? `<a class="btn ${dark ? 'amber' : ''}" href="#/lesson/${n.id}">Next: ${esc(n.title)} ${I('arrow')}</a>` : `<a class="btn ${dark ? 'amber' : ''}" href="#/projects/${ALL_MODULES[i].course}">${I('trophy')}Projects for this track</a>`}${paper ? `<a class="btn ${dark ? 'light' : 'line'}" href="#/read/arxiv:${paper.arxiv}">${I('book')}Read: ${esc(paper.title.slice(0, 36))}${paper.title.length > 36 ? '…' : ''}</a>` : ''}`;
}

// ---------- projects ----------
async function viewProjects(main, only = '') {
  setCtx('projects', 'Projects', 'The student is browsing industry projects: ' + PROJECTS.map((p) => p.title).join('; '));
  const f = { course: COURSES.some((c) => c.id === only) ? only : 'all', level: 'all', q: '' };
  const done = (p) => [...Array(p.steps)].filter((_, k) => S.progress.get(`${p.id}:${k + 1}`)?.status === 'completed').length;
  main.innerHTML = `${pagehead('Portfolio', 'Industry projects', `${PROJECTS.length} projects modelled on what data teams, software houses and big tech companies ask new hires to build. Each is a stakeholder brief, built in graded steps that run real Python against hidden tests; later steps build on your earlier code.`)}
    <div class="row" style="margin-bottom:var(--s4)"><div class="chips" id="pc"><button class="${f.course === 'all' ? 'on' : ''}" data-c="all">All tracks</button>${COURSES.map((c) => `<button class="${f.course === c.id ? 'on' : ''}" data-c="${c.id}">${esc(c.title)}</button>`).join('')}</div></div>
    <div class="row between" style="margin-bottom:var(--s5)"><div class="seg" id="pl">${['all', 'Beginner', 'Intermediate', 'Advanced'].map((l) => `<button class="${l === 'all' ? 'on' : ''}" data-l="${l}">${l === 'all' ? 'All levels' : l}</button>`).join('')}</div><label class="sr" for="pq">Filter projects</label><input id="pq" placeholder="Filter by skill or role, e.g. SQL, RAG, MLOps" style="max-width:360px"></div>
    <div id="plist" class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr))"></div>`;
  const draw = () => {
    const q = f.q.toLowerCase();
    const list = PROJECTS.filter((p) => (f.course === 'all' || p.course === f.course) && (f.level === 'all' || p.level === f.level) && (!q || `${p.title} ${p.skills.join(' ')} ${p.roles.join(' ')} ${p.tools.join(' ')} ${p.domain}`.toLowerCase().includes(q)));
    $('#plist').innerHTML = list.map((p) => { const d = done(p), c = courseById(p.course); return `<a class="card spot" href="#/project/${p.slug}" style="color:inherit;text-decoration:none;display:flex;flex-direction:column;gap:12px;padding:0;overflow:hidden">
      <div style="aspect-ratio:21/8;background:var(--night) url(${COVER(p.course)}) center/cover;position:relative"><span class="pill dark" style="position:absolute;left:14px;top:14px">${esc(c?.title || p.course)}</span><span class="pill ${p.level === 'Advanced' ? 'amber' : p.level === 'Beginner' ? 'good' : 'accent'}" style="position:absolute;right:14px;top:14px">${esc(p.level)}</span></div>
      <div style="padding:0 var(--s5) var(--s5);display:flex;flex-direction:column;gap:10px;flex:1"><h3 class="h2" style="margin:0;font-size:1.4rem">${esc(p.title)}</h3>
      ${p.trend ? `<p class="small muted" style="margin:0">${esc(p.trend.length > 190 ? p.trend.slice(0, 190) + '…' : p.trend)}</p>` : ''}
      <div class="chip-row">${p.skills.slice(0, 4).map((k) => `<span class="tag">${esc(k)}</span>`).join('')}</div>
      <div class="row between small muted" style="margin-top:auto"><span>${I('clock', 15)} ${Math.round(p.minutes / 6) / 10} h · ${p.steps} steps${p.roles.length ? ` · ${esc(p.roles.slice(0, 2).join(', '))}` : ''}</span><span>${d}/${p.steps}</span></div>
      <div class="bar accent"><i style="--w:${(d / p.steps) * 100}%"></i></div></div></a>`; }).join('') || '<p class="muted">No projects match these filters.</p>';
  };
  $$('#pc button').forEach((b) => b.onclick = () => { f.course = b.dataset.c; $$('#pc button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $$('#pl button').forEach((b) => b.onclick = () => { f.level = b.dataset.l; $$('#pl button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $('#pq').oninput = (e) => { f.q = e.target.value.trim(); draw(); };
  draw();
}
async function viewProject(main, cid) {
  if (!/^[a-z0-9-]+$/.test(cid || '')) return viewNotFound(main);
  const my = S.seq; const P = await loadProject(cid); if (gone(my)) return; if (!P) return viewNotFound(main);
  const c = courseById(P.course) || COURSES[0];
  setCtx(`project:${cid}`, `Project: ${P.title}`, `PROJECT BRIEF:\n${P.brief}\n\nDATA:\n${P.data}`.slice(0, 12000));
  const st = (k) => S.progress.get(`${P.id}:${k}`)?.status === 'completed';
  const key = (k) => `proj:${P.id}:${k}`;
  await loadCode(P.steps.map((_, k) => `${P.id}:${k + 1}`)).catch(() => {}); if (gone(my)) return;
  const saved = (k) => getCode(`${P.id}:${k}`) ?? (() => { try { return localStorage.getItem(key(k)); } catch { return null; } })();
  main.innerHTML = `<div class="course-hero panel-dark" style="--tc:var(--t-${P.course})"><div class="txt"><a class="link small" href="#/projects" style="color:var(--night-muted)">${I('arrowLeft', 16)} All projects</a><div class="eyebrow">${esc(c.title)} · ${esc(P.level || 'Intermediate')} · ${esc(P.domain)} · about ${Math.round(P.minutes / 60 * 10) / 10} h</div><h1 class="display" style="font-size:clamp(2.2rem,4.4vw,3.6rem);color:var(--night-text)">${esc(P.title)}</h1>
      <div class="row"><span class="num" style="font-size:2.6rem;color:var(--night-text)" id="pdone">${P.steps.filter((_, k) => st(k + 1)).length}<small>/ ${P.steps.length} steps</small></span></div></div><div class="art" style="background-image:url(${COVER(P.course)})"></div></div>
    <div class="lesson-shell proj"><article class="article" style="max-width:820px">
      ${P.trend || P.skills?.length ? `<div class="grid g2" style="margin-bottom:var(--s6)">${P.trend ? `<div class="card"><div class="eyebrow">Why companies build this</div><p style="margin:10px 0 0;color:var(--ink-2)">${esc(P.trend)}</p>${P.roles?.length ? `<p class="small muted" style="margin:10px 0 0">Roles that do this work: ${esc(P.roles.join(', '))}</p>` : ''}</div>` : ''}${P.skills?.length ? `<div class="card"><div class="eyebrow">Skills you practise</div><div class="chip-row" style="margin-top:12px">${P.skills.map((k) => `<span class="tag">${esc(k)}</span>`).join('')}</div>${P.tools?.length ? `<p class="small muted" style="margin:12px 0 0">In production teams use: ${esc(P.tools.join(', '))}</p>` : ''}</div>` : ''}</div>` : ''}
      <h2 class="h2">The brief</h2><div class="prose">${md(P.brief)}</div>
      <div class="callout case"><div class="eyebrow">The data</div><div class="prose" style="font-size:1.02rem">${md(P.data)}</div></div>
      ${P.steps.map((s, k) => `<details class="proj-step ${st(k + 1) ? 'done' : ''}" id="step${k + 1}" ${!st(k + 1) && P.steps.slice(0, k).every((_, j) => st(j + 1)) ? 'open' : ''}><summary><span class="sn">${k + 1}</span><div><div class="h3" style="margin:0">${esc(s.h)}</div><div class="muted small">${st(k + 1) ? 'Passed' : k && !st(k) ? 'Pass the previous step first' : 'Ready'}</div></div>${st(k + 1) ? `<span class="pill good">${I('check', 14)} Passed</span>` : I('chevronDown')}</summary>
        <div class="body"><div class="prose" style="font-size:1.04rem">${md(s.md)}</div>
        <div class="lab"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>step_${k + 1}.py<span style="margin-left:auto">runs after your earlier steps</span></div><textarea class="editor" data-code="${k + 1}" spellcheck="false" aria-label="Step ${k + 1} code">${esc(saved(k + 1) || s.starter)}</textarea>
          <div class="actions"><button class="btn amber sm" data-run="${k + 1}">${I('play', 16)}Run tests</button><button class="btn sm" style="background:var(--night-2)" data-stuck="${k + 1}">Ask Alan for a hint</button><button class="btn sm ghost" style="color:var(--night-muted)" data-reset="${k + 1}">Reset</button></div><div class="out" data-out="${k + 1}">Output appears here.</div></div></div></details>`).join('')}
      <div class="grid g2" style="margin-top:var(--s6)"><div class="card"><div class="eyebrow">A strong final write-up includes</div><ul class="keypoints" style="margin-top:12px">${P.rubric.map((r) => `<li>${esc(r)}</li>`).join('')}</ul></div><div class="card"><div class="eyebrow">Stretch goals</div><ul class="keypoints" style="margin-top:12px">${P.stretch.map((r) => `<li>${esc(r)}</li>`).join('')}</ul></div></div>
    </article><aside class="aside"><div class="card"><div class="eyebrow">Steps</div><div style="margin-top:8px">${P.steps.map((s, k) => `<a class="list-row" href="#/project/${cid}" data-to="step${k + 1}"><span class="ix ${st(k + 1) ? 'done' : ''}">${st(k + 1) ? I('check', 14) : k + 1}</span><span class="grow small">${esc(s.h)}</span></a>`).join('')}</div></div></aside></div>`;
  $$('[data-to]').forEach((a) => a.onclick = (e) => { e.preventDefault(); const d = document.getElementById(a.dataset.to); d.open = true; d.scrollIntoView({ behavior: 'smooth' }); });
  P.steps.forEach((s, k) => {
    const n = k + 1, sel = (a) => $(`[data-${a}="${n}"]`);
    bindCode({ code: sel('code'), run: sel('run'), out: sel('out'), reset: sel('reset'), stuck: sel('stuck'), starter: s.starter, key: key(n), ref: `${P.id}:${n}`,
      build: (v) => {
        const prev = P.steps.slice(0, k).map((p, j) => saved(j + 1) || p.starter);
        return [...P.steps.slice(0, k + 1).map((p) => p.setup || ''), ...prev, v, s.tests].join('\n\n');
      },
      ctx: (v) => [`project:${cid}`, `Project step ${n}: ${s.h}`, `PROJECT: ${P.title}\nSTEP ${n}: ${s.h}\n${s.md}\n\nSTUDENT CODE:\n${v}\n\nLAST OUTPUT:\n${S.lastRun?.out || '(not run yet)'}`],
      onPass: async () => { if (!(await setProgress(`${P.id}:${n}`, 'completed', 100))) return; const box = document.getElementById(`step${n}`); box.classList.add('done'); const all = P.steps.every((_, j) => st(j + 1)); $('#pdone').innerHTML = `${P.steps.filter((_, j) => st(j + 1)).length}<small>/ ${P.steps.length} steps</small>`; if (all) { await setProgress(P.id, 'completed', 100); confetti(); toast('Project complete. Write up your findings using the rubric below.', 6000); } else { const nx = document.getElementById(`step${n + 1}`); if (nx) { nx.open = true; nx.scrollIntoView({ behavior: 'smooth' }); } } },
    });
  });
}

// ---------- library + reader ----------
const myTitles = () => { try { return JSON.parse(localStorage.getItem('arxivTitles') || '{}'); } catch { return {}; } };
function uploadSheet(prefill = {}, file = null) {
  const m = modal(`<h2 class="h2">Upload to your library</h2><p class="muted small" style="margin:0">Books, papers, articles or notes as PDF, up to 50 MB. You get the same reader, page checks and Alan explanations.</p><form id="uf"><label for="ufile">PDF file</label><input id="ufile" type="file" accept="application/pdf" multiple required><label for="ut">Title</label><input id="ut" required value="${esc(prefill.title || '')}"><div class="grid g2" style="gap:12px"><div><label for="uk">Type</label><select id="uk"><option value="book" ${prefill.kind === 'book' ? 'selected' : ''}>Book</option><option value="paper" ${prefill.kind === 'paper' ? 'selected' : ''}>Paper</option><option value="article">Article or notes</option></select></div><div><label for="ul">Level</label><select id="ul">${LEVELS.map((l, i) => `<option value="${i + 1}" ${prefill.level === i + 1 ? 'selected' : ''}>${i + 1} · ${l}</option>`).join('')}</select></div></div><label for="uc">Track</label><select id="uc">${COURSES.map((c) => `<option value="${c.id}" ${prefill.course === c.id ? 'selected' : ''}>${c.title}</option>`).join('')}</select>${S.profile.role === 'admin' ? '<label><input type="checkbox" id="upub" style="width:auto"> Share with all students (only for material you have the right to share)</label>' : ''}<p class="small muted">Private uploads are visible only to you. Only upload material you own or have the right to use.</p><div class="row"><button class="btn" id="ugo">${I('upload', 16)}Upload</button><button type="button" class="btn ghost" id="ucancel">Cancel</button></div><div class="err" id="uerr"></div></form>`);
  if (file) { const dt = new DataTransfer(); dt.items.add(file); $('#ufile', m).files = dt.files; if (!$('#ut', m).value) $('#ut', m).value = file.name.replace(/\.pdf$/i, '').replace(/[_-]+/g, ' '); }
  $('#ufile', m).onchange = (e) => { if (e.target.files.length > 1) { const fs = [...e.target.files]; m.close(); bulkSheet(fs, prefill); return; } const f = e.target.files[0]; if (f && !$('#ut', m).value) $('#ut', m).value = f.name.replace(/\.pdf$/i, '').replace(/[_-]+/g, ' '); };
  $('#ucancel', m).onclick = () => m.close();
  $('#uf', m).onsubmit = async (e) => {
    e.preventDefault(); const f = $('#ufile', m).files[0];
    if (!f || f.type !== 'application/pdf') return ($('#uerr', m).textContent = 'Choose a PDF file.');
    if (f.size > 50 * 1048576) return ($('#uerr', m).textContent = 'File is larger than 50 MB.');
    busy($('#ugo', m), true); $('#ugo', m).lastChild.textContent = 'Uploading';
    const path = `${S.user.id}/${crypto.randomUUID()}.pdf`;
    const { error } = await sb.storage.from('uploads').upload(path, f, { contentType: 'application/pdf' });
    if (error) { $('#uerr', m).textContent = error.message; busy($('#ugo', m), false); $('#ugo', m).lastChild.textContent = 'Upload'; return; }
    const { data: row, error: e2 } = await sb.from('library_items').insert({ owner: S.user.id, title: $('#ut', m).value.trim().slice(0, 200), kind: $('#uk', m).value, level: +$('#ul', m).value, course: $('#uc', m).value, storage_path: path, is_public: !!$('#upub', m)?.checked }).select('id').single();
    if (e2) { $('#uerr', m).textContent = e2.message; busy($('#ugo', m), false); $('#ugo', m).lastChild.textContent = 'Upload'; return; }
    m.close(); toast('Uploaded. Opening it now.'); location.hash = `#/read/up:${row.id}`;
  };
}
// A title from a file name: drop the extension, separators, download-site tags, ISBNs and copy numbers.
const titleFromFile = (name) => {
  let n = name.replace(/\.pdf$/i, '').replace(/\((z-lib\.org|www\.[^)]*)\)|[-_ ]*(PDF Room|compress(ed)?)\b/gi, '').replace(/\b97[89]\d{10}\b|\b\d{9}[\dX]\b/g, '').replace(/\s*\(\d\)\s*$/, '');
  if (!/\s/.test(n)) n = n.replace(/[-_]+/g, ' '); // a slug such as machine-learning-with-python
  n = n.replace(/_ /g, ': ').replace(/_/g, ' ').replace(/[\s\-–:]+$/, '').replace(/\s{2,}/g, ' ').trim();
  return n.replace(/^./, (c) => c.toUpperCase());
};
// Many PDFs in one go: shared type, level and track, a title per file, uploaded one after another with progress.
function bulkSheet(files, prefill = {}) {
  const pdfs = files.filter((f) => f.type === 'application/pdf' || /\.pdf$/i.test(f.name)), skipped = files.length - pdfs.length;
  const m = modal(`<h2 class="h2">Upload ${pdfs.length} PDFs</h2><p class="muted small" style="margin:0">Check the titles, then upload them all. Files over 50 MB are skipped.${skipped ? ` ${skipped} file${skipped > 1 ? 's are' : ' is'} not a PDF and will be left out.` : ''}</p>
    <div class="grid g2" style="gap:12px;margin-top:12px"><div><label for="bk">Type for all</label><select id="bk"><option value="book">Book</option><option value="paper">Paper</option><option value="article">Article or notes</option></select></div><div><label for="bl">Level for all</label><select id="bl">${LEVELS.map((l, i) => `<option value="${i + 1}" ${(prefill.level || 1) === i + 1 ? 'selected' : ''}>${i + 1} · ${l}</option>`).join('')}</select></div></div>
    ${S.profile.role === 'admin' ? '<label><input type="checkbox" id="bpub" style="width:auto"> Share all with every student (only for material you have the right to share)</label>' : ''}
    <div class="bulk" role="list">${pdfs.map((f, i) => `<div class="bulkrow" role="listitem"><label class="sr" for="bt${i}">Title for ${esc(f.name)}</label><input id="bt${i}" value="${esc(titleFromFile(f.name))}"><label class="sr" for="bc${i}">Track</label><select id="bc${i}">${COURSES.map((c) => `<option value="${c.id}" ${(prefill.course || 'ds') === c.id ? 'selected' : ''}>${c.title}</option>`).join('')}</select><span class="small muted" id="bs${i}">${f.size > 50 * 1048576 ? 'Too large' : `${(f.size / 1048576).toFixed(1)} MB`}</span></div>`).join('')}</div>
    <div class="row" style="margin-top:12px"><button class="btn" id="bgo">${I('upload', 16)}Upload all</button><button type="button" class="btn ghost" id="bcancel">Cancel</button><span class="small muted" id="bprog" role="status"></span></div>`, true);
  let stop = false;
  $('#bcancel', m).onclick = () => { stop = true; m.close(); };
  $('#bgo', m).onclick = async () => {
    busy($('#bgo', m), true); let ok = 0, fail = 0; const pub = !!$('#bpub', m)?.checked;
    for (const [i, f] of pdfs.entries()) {
      if (stop) return;
      const st = $(`#bs${i}`, m); if (f.size > 50 * 1048576) { fail++; continue; }
      $('#bprog', m).textContent = `Uploading ${i + 1} of ${pdfs.length}`; st.textContent = 'Uploading';
      const path = `${S.user.id}/${crypto.randomUUID()}.pdf`;
      const { error } = await sb.storage.from('uploads').upload(path, f, { contentType: 'application/pdf' });
      const r = error ? { error } : await sb.from('library_items').insert({ owner: S.user.id, title: ($(`#bt${i}`, m).value.trim() || f.name).slice(0, 200), kind: $('#bk', m).value, level: +$('#bl', m).value, course: $(`#bc${i}`, m).value, storage_path: path, is_public: pub });
      if (r.error) { fail++; st.textContent = 'Failed'; st.className = 'small err'; } else { ok++; st.textContent = 'Done'; st.className = 'small good-t'; }
    }
    $('#bprog', m).textContent = `${ok} uploaded${fail ? `, ${fail} not uploaded` : ''}.`;
    $('#bgo', m).outerHTML = `<a class="btn" href="#/library/shelf" id="bdone">Open my shelf</a>`; $('#bdone', m).onclick = () => m.close();
    $('#bcancel', m).textContent = 'Close';
  };
}
function arxivSheet() {
  const m = modal(`<h2 class="h2">Add a paper from arXiv</h2><p class="muted small" style="margin:0">Paste an arXiv link or ID, for example https://arxiv.org/abs/1404.1100. It is downloaded once and opens in the reader with page checks and Alan.</p><form id="af"><label for="aid">arXiv link or ID</label><input id="aid" required placeholder="https://arxiv.org/abs/…"><label for="atl">Title (optional)</label><input id="atl"><div class="row" style="margin-top:14px"><button class="btn">Open in reader</button><button type="button" class="btn ghost" id="acancel">Cancel</button></div><div class="err" id="aerr"></div></form>`);
  $('#acancel', m).onclick = () => m.close();
  $('#af', m).onsubmit = (e) => {
    e.preventDefault(); const v = $('#aid', m).value.trim();
    const id = (v.match(/(\d{4}\.\d{4,5})(v\d+)?/) || [])[1];
    if (!id) return ($('#aerr', m).textContent = 'That does not look like an arXiv ID (e.g. 1404.1100).');
    const t = $('#atl', m).value.trim(); if (t) { const all = myTitles(); all[id] = t.slice(0, 200); try { localStorage.setItem('arxivTitles', JSON.stringify(all)); } catch { /* ignore */ } }
    m.close(); location.hash = `#/read/arxiv:${id}`;
  };
}
const uniCard = (u) => `<a class="card spot" href="${esc(u.url)}" target="_blank" rel="noopener" style="color:inherit;text-decoration:none;display:flex;flex-direction:column;gap:8px"><div class="row between"><span class="pill">${esc(u.uni)} · ${esc(u.code)}</span><span class="muted tiny">${esc(TIERS.find((t) => t.id === u.tier).title)} · ${esc(courseById(u.course)?.title || '')}</span></div><div class="h3" style="margin:0;font-family:var(--serif);font-weight:400;font-size:1.25rem;line-height:1.25">${esc(u.title)}</div><p class="small" style="margin:0;color:var(--ink-2)">${esc(u.why)}</p><p class="muted tiny" style="margin:0">${I('external', 13)} ${esc(u.has)}</p></a>`;
const paperCard = (b) => { const m = paperMap(b.arxiv); const t = TIERS.find((x) => x.id === tierOf(b)).title; return `<a class="card spot" href="#/read/arxiv:${b.arxiv}" style="color:inherit;text-decoration:none;display:flex;gap:16px"><span class="ix" style="width:44px;height:44px;border-radius:12px;background:${b.kind === 'book' ? 'var(--ink)' : 'var(--accent-soft)'};color:${b.kind === 'book' ? 'var(--paper)' : 'var(--accent-ink)'};display:grid;place-items:center;flex:none">${I(b.kind === 'book' ? 'book' : 'file')}</span><div><div class="row" style="gap:6px;margin-bottom:6px">${b.gentle ? '<span class="pill good">Start here</span>' : ''}<span class="pill">${t}</span>${m.questions.length ? `<span class="pill amber">${m.questions.length} researcher question${m.questions.length > 1 ? 's' : ''}</span>` : ''}</div><div class="h3" style="margin:0 0 4px">${esc(b.title)}</div><div class="muted small">${esc(b.authors)} · ${b.year} · ${esc(courseById(b.course)?.title || '')}</div><div class="small" style="color:var(--ink-2);margin-top:6px">${esc(b.why)}</div>${m.first.length || m.next.length ? `<div class="muted tiny" style="margin-top:6px">${m.first.length ? `Read ${m.first.length} first` : 'No prerequisites'}${m.next.length ? ` · leads to ${m.next.length}` : ''}</div>` : ''}</div></a>`; };

async function viewLibrary(main, arg) {
  const tab = ['papers', 'books', 'uni', 'shelf'].includes(arg) ? arg : 'papers';
  setCtx('library', 'Library', 'The student is browsing the library of papers, books and university courses.');
  const my = S.seq;
  const [{ data: ups }, { data: rd }, acc] = await Promise.all([sb.from('library_items').select('*').order('created_at', { ascending: false }), sb.from('reading').select('doc_id,page,pages_read,total_pages').eq('user_id', S.user.id), loadAccess()]);
  if (gone(my)) return;
  const f = { course: 'all' };
  const titles = myTitles();
  const added = (rd || []).filter((r) => r.doc_id.startsWith('arxiv:') && !LIBRARY.some((b) => `arxiv:${b.arxiv}` === r.doc_id));
  const papers = LIBRARY.filter((b) => b.kind === 'paper');
  const TABS = [['papers', `Research papers (${papers.length})`], ['books', `Books (${BOOKS.filter(notUploaded(ups)).length + LIBRARY.length - papers.length + (ups || []).filter((u) => u.is_public && u.kind !== 'paper').length})`], ['uni', `University courses (${UNIVERSITY.length})`], ['shelf', 'My shelf']];
  main.innerHTML = `${pagehead('In-app reading', 'Library', 'Papers in three levels, the essential books, and free courses from MIT, Stanford, Harvard, Berkeley, CMU and Caltech. Papers open inside the app with questions while you read, a map of what to read before and after, and a coach that teaches you to think like a researcher.', `<button class="btn line" id="addarx">${I('plus')}Add arXiv paper</button><button class="btn" id="up">${I('upload')}Upload PDF</button>`)}
    <div class="seg" id="ltab" style="margin-bottom:var(--s6)">${TABS.map(([k, v]) => `<button data-t="${k}" class="${k === tab ? 'on' : ''}">${v}</button>`).join('')}</div>
    <section data-p="papers"><div class="row" style="margin-bottom:var(--s5)"><div class="chips" id="fc"><button class="on" data-c="all">All tracks</button>${COURSES.map((c) => `<button data-c="${c.id}">${esc(c.title)}</button>`).join('')}</div></div>
      <div class="card flat" style="margin-bottom:var(--s6);display:flex;gap:14px;align-items:flex-start">${I('spark', 22)}<p class="small" style="margin:0;color:var(--ink-2)">New to papers? Start at <b>Beginner</b>. Each paper shows what to read first and what it led to. While you read, Alan asks short questions, and at set pages asks what research question <i>you</i> would ask, then shows the question a real researcher asked there and the paper they wrote about it.</p></div>
      <div id="lst"></div></section>
    <section data-p="books"><p class="muted" style="margin:0 0 var(--s4);max-width:70ch">Search every book by title or author. Free editions open for everyone. Commercial books in the school library show a lock: ask for access from the book, and the head of school answers, sometimes with a note. You can also upload your own copy; your uploads stay private to you.</p>
      <label class="search-field" for="bookq">${I('search', 18)}<input id="bookq" type="search" placeholder="Search all books by title or author" autocomplete="off"></label>
      <div class="row" style="margin-bottom:var(--s5);gap:12px"><div class="chips" id="bc"><button class="on" data-bc="all">All tracks</button>${COURSES.map((c) => `<button data-bc="${c.id}">${esc(c.title)}</button>`).join('')}</div><label class="row small" style="gap:6px;margin:0"><input type="checkbox" id="bfree" style="width:auto;min-height:0"> Free only</label></div>
      <div id="school"></div>
      <p class="muted small" id="bcount" style="margin:0 0 var(--s4)"></p><div class="grid g3" id="blst"></div>
      <details class="card flat" style="margin-top:var(--s6)"><summary class="small"><b>Books Alan can quote</b>, and their licences</summary><p class="small muted" style="margin:10px 0 6px">When you ask Alan something, he searches these openly licensed books and names the chapter he used. Nothing from paid books is stored or searched.</p><ul class="small" style="margin:0">${[['Dive into Deep Learning', 'Zhang, Lipton, Li, Smola', 'CC BY-SA 4.0'], ['Think Python (3rd edition)', 'Allen B. Downey', 'CC BY-NC-SA 4.0'], ['Think Stats (3rd edition)', 'Allen B. Downey', 'CC BY-NC-SA 4.0'], ['Apache Spark documentation', 'The Apache Software Foundation', 'Apache 2.0']].map(([t, b, l]) => `<li>${t}, ${b} (${l})</li>`).join('')}</ul></details>
      <h2 class="h2" style="margin:var(--s7) 0 var(--s4)">Open books you can read in the app</h2><div class="grid g2">${LIBRARY.filter((b) => b.kind === 'book').map(paperCard).join('')}</div>
      <div class="split" style="margin-top:var(--s7)"><div><div class="eyebrow">Read online</div><h2 class="h2" style="margin-top:10px">References we link to</h2></div><div>${READ_ONLINE.map((r) => `<a class="list-row" href="${esc(r.url)}" target="_blank" rel="noopener">${I('external')}<div class="grow"><div class="t">${esc(r.title)}</div><div class="muted small">${esc(r.note)}</div></div></a>`).join('')}</div></div></section>
    <section data-p="uni"><p class="muted" style="margin:0 0 var(--s5);max-width:72ch">Real courses that top universities publish for free: lecture videos, notes, assignments and textbooks. They open on the university's own site. Take them alongside the matching track here; Alan can explain anything you meet in them.</p>
      ${TIERS.map((t) => { const u = UNIVERSITY.filter((x) => x.tier === t.id); return u.length ? `<h2 class="h2" style="margin:var(--s5) 0 6px">${t.title}</h2><div class="grid g2" style="margin-bottom:var(--s5)">${u.map(uniCard).join('')}</div>` : ''; }).join('')}
      <p class="muted small">New lectures from Stanford Online and MIT OpenCourseWare also appear in Insights → Videos.</p></section>
    <section data-p="shelf"><div class="split"><div><h2 class="h2" style="margin-top:0">Your uploads and added papers${S.profile.role === 'admin' ? ', and the school library' : ''}</h2><p class="muted small">Drop one PDF or many on the box to upload them. Reading progress is saved for every document.</p>
      <div id="drop" class="card flat" style="border-style:dashed;text-align:center;padding:var(--s6);cursor:pointer;margin-top:var(--s4)">${I('upload', 26)}<p style="margin:10px 0 0"><b>Drop PDFs here</b> or click to choose. You can pick many at once.</p><p class="muted small" style="margin:4px 0 0">Books, research papers, articles, lecture notes</p></div></div>
      <div>${(ups || []).map((u) => `<a class="list-row" href="#/read/up:${u.id}"><span class="ix">${u.level || '–'}</span><div class="grow"><div class="t">${esc(u.title)}</div><div class="muted small">${esc(u.kind)}${u.course ? ' · ' + esc(courseById(u.course)?.title || u.course) : ''}${u.is_public ? (u.access === 'restricted' ? ' · shared, restricted' : ' · shared with all students') : ' · private'}</div></div>${I('chevron')}</a>`).join('')}
        ${added.map((r) => { const id = r.doc_id.slice(6); return `<a class="list-row" href="#/read/${esc(r.doc_id)}"><span class="ix">${I('file', 15)}</span><div class="grow"><div class="t">${esc(titles[id] || `arXiv ${id}`)}</div><div class="muted small">Added from arXiv · page ${r.page} of ${r.total_pages || '?'}</div></div>${I('chevron')}</a>`; }).join('')}
        ${!(ups || []).length && !added.length ? '<p class="muted">Nothing here yet. Upload a PDF or add an arXiv paper.</p>' : ''}
        ${acc.reqs.length ? `<h3 class="h3" style="margin:var(--s6) 0 6px">My book requests</h3>${acc.reqs.map((r) => { const b = (ups || []).find((u) => u.id === r.item_id); return `<div class="list-row"><span class="ix">${I(r.status === 'approved' ? 'check' : r.status === 'declined' ? 'close' : 'clock', 15)}</span><div class="grow"><div class="t">${esc(b?.title || 'A book that was removed')}</div><div class="muted small">${r.status === 'pending' ? 'Waiting for an answer' : r.status === 'approved' ? 'Approved' : 'Declined'} · ${shortDate(r.decided_at || r.created_at)}${r.note ? ` · “${esc(r.note)}”` : ''}</div></div></div>`; }).join('')}` : ''}</div></div></section>`;
  const showTab = (t) => { $$('#ltab button').forEach((x) => x.classList.toggle('on', x.dataset.t === t)); $$('section[data-p]', main).forEach((s) => { s.hidden = s.dataset.p !== t; }); };
  $$('#ltab button').forEach((b) => b.onclick = () => showTab(b.dataset.t));
  $('#up').onclick = () => uploadSheet(); $('#addarx').onclick = arxivSheet;
  // Books: Alan's six core books per track first, then by level. 193 books, so filters by track and free editions.
  const bookCard = (b, i) => `<div class="card" style="display:flex;flex-direction:column;gap:10px"><div class="row between"><span class="row" style="gap:6px">${b.core ? '<span class="pill accent">Core book</span>' : ''}<span class="pill ${b.access === 'free' ? 'good' : 'amber'}">${b.access === 'free' ? 'Free edition' : 'Paid book'}</span></span><span class="muted tiny">${esc(courseById(b.course)?.title || '')} · Level ${b.level}</span></div><div class="h3" style="margin:0;font-family:var(--serif);font-weight:400;font-size:1.3rem;line-height:1.25">${esc(b.title)}</div><div class="muted small">${esc(b.by)}${b.year ? ` · ${b.year}` : ''}</div>${b.why ? `<p class="small" style="margin:0;color:var(--ink-2)">${esc(b.why)}</p>` : ''}<div class="row" style="margin-top:auto">${b.url ? `<a class="btn sm ${b.access === 'free' ? '' : 'line'}" href="${esc(b.url)}" target="_blank" rel="noopener">${I('external', 15)}${b.access === 'free' ? 'Read free online' : 'Companion site'}</a>` : ''}${b.access === 'free' && b.url ? '' : `<button class="btn sm line" data-upbook="${i}">${I('upload', 15)}Upload my copy</button>`}</div></div>`;
  // School library: shared uploads, by track, then Beginner → Intermediate → Master; cheat sheets and notes apart.
  const SL = [[1, 2, 'Beginner'], [3, 3, 'Intermediate'], [4, 5, 'Master']];
  const drawSchool = (c) => {
    const q = flat($('#bookq')?.value || '').split(' ').filter(Boolean), hit = (t) => q.every((k) => flat(t).includes(k));
    const pub = (ups || []).filter((u) => u.is_public && u.kind !== 'paper' && (c === 'all' || u.course === c) && hit(u.title));
    const row = (u) => {
      if (canRead(u, acc)) return `<a class="list-row" href="#/read/up:${u.id}"><span class="ix">${I(u.kind === 'book' ? 'book' : 'file', 15)}</span><div class="grow"><div class="t">${esc(u.title)}</div>${u.access === 'restricted' && S.profile.role !== 'admin' ? '<div class="muted small">You have access</div>' : ''}</div>${I('chevron')}</a>`;
      const r = reqState(u, acc), st = !r ? 'Ask for access' : r.status === 'pending' ? 'Requested, waiting for an answer' : r.status === 'declined' ? `Declined${r.note ? `: “${esc(r.note.slice(0, 90))}”` : ''}` : 'Approved';
      return `<button class="list-row locked" data-req="${u.id}"><span class="ix">${I('lock', 15)}</span><div class="grow"><div class="t">${esc(u.title)}</div><div class="muted small">${st}</div></div>${I('chevron')}</button>`;
    };
    const sec = (t, xs) => xs.length ? `<h3 class="small" style="margin:var(--s4) 0 2px;color:var(--ink-2)">${t} <span class="muted">(${xs.length})</span></h3><div class="card flat" style="padding:4px 16px">${xs.map(row).join('')}</div>` : '';
    $('#school').innerHTML = pub.length ? `<h2 class="h2" style="margin:0 0 6px">School library</h2><p class="muted small" style="margin:0 0 var(--s2)">Books and notes your school shares. Open ones read here with Alan; ${I('lock', 13)} marks a commercial book you need permission for.</p>${COURSES.filter((k) => pub.some((u) => u.course === k.id)).map((k) => { const mine = pub.filter((u) => u.course === k.id).sort((a, b) => a.title.localeCompare(b.title)); return `<details class="card flat" style="margin:0 0 var(--s3)" ${c !== 'all' || q.length ? 'open' : ''}><summary class="h3" style="margin:0">${esc(k.title)} <span class="muted small">${mine.length}</span></summary>${SL.map(([a, b, t]) => sec(t, mine.filter((u) => u.kind === 'book' && (u.level || 1) >= a && (u.level || 1) <= b))).join('')}${sec('Cheat sheets and notes', mine.filter((u) => u.kind === 'article'))}</details>`; }).join('')}<div style="margin-bottom:var(--s6)"></div>` : (q.length ? '<p class="muted">No school library book matches. More books below.</p>' : '');
    $$('[data-req]', $('#school')).forEach((b) => b.onclick = () => requestSheet(ups.find((u) => u.id === b.dataset.req), acc, drawBooks));
  };
  const fresh = notUploaded(ups);
  const drawBooks = () => {
    const c = $('#bc .on')?.dataset.bc || 'all', free = $('#bfree')?.checked;
    drawSchool(c);
    const q = flat($('#bookq')?.value || '').split(' ').filter(Boolean);
    const list = BOOKS.map((b, i) => [b, i]).filter(([b]) => fresh(b) && q.every((k) => flat(`${b.title} ${b.by}`).includes(k)) && (c === 'all' || b.course === c) && (!free || b.access === 'free')).sort(([a], [b]) => (b.core ? 1 : 0) - (a.core ? 1 : 0) || a.level - b.level);
    $('#bcount').textContent = `${list.length} more books${(ups || []).some((u) => u.is_public) ? ' not in the school library' : ''}${c === 'all' ? '' : ` for ${courseById(c).title}`}${free ? ', free editions only' : ''}`;
    $('#blst').innerHTML = list.map(([b, i]) => bookCard(b, i)).join('');
    $$('[data-upbook]').forEach((x) => x.onclick = () => { const k = BOOKS[+x.dataset.upbook]; uploadSheet({ title: k.title, kind: 'book', level: k.level, course: k.course }); });
  };
  $$('#bc button').forEach((x) => x.onclick = () => { $$('#bc button').forEach((y) => y.classList.toggle('on', y === x)); drawBooks(); });
  $('#bfree').onchange = drawBooks; $('#bookq').oninput = drawBooks; drawBooks();
  const drop = $('#drop');
  drop.onclick = () => uploadSheet();
  drop.ondragover = (e) => { e.preventDefault(); drop.style.borderColor = 'var(--accent)'; };
  drop.ondragleave = () => { drop.style.borderColor = ''; };
  drop.ondrop = (e) => { e.preventDefault(); drop.style.borderColor = ''; const fs = [...e.dataTransfer.files].filter((x) => x.type === 'application/pdf'); if (!fs.length) return toast('Drop PDF files.'); fs.length > 1 ? bulkSheet(fs) : uploadSheet({}, fs[0]); };
  const draw = () => {
    const items = papers.filter((b) => f.course === 'all' || b.course === f.course).sort((a, b) => (b.gentle - a.gentle) || a.level - b.level || a.year - b.year);
    $('#lst').innerHTML = TIERS.map((t, i) => { const it = items.filter((b) => tierOf(b) === t.id); return `<div class="level" style="padding-bottom:0"><div style="display:grid;grid-template-columns:72px 1fr;gap:16px;align-items:center"><span class="lvn">${i + 1}</span><div><h2 class="h2" style="margin:0">${t.title} <span class="muted" style="font-size:1rem">· ${it.length} papers</span></h2><p class="muted small" style="margin:4px 0 0">${t.blurb}</p></div></div></div><div class="grid g2" style="margin:var(--s4) 0 var(--s6)">${it.map(paperCard).join('') || '<p class="muted">No papers at this level for this track yet.</p>'}</div>`; }).join('');
  };
  $$('#fc button').forEach((b) => b.onclick = () => { f.course = b.dataset.c; $$('#fc button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  draw(); showTab(tab);
}

async function viewRead(main, ref) {
  const my = S.seq;
  const [kind, id] = ref.split(':');
  let title, bucket, path;
  if (kind === 'arxiv') { const b = LIBRARY.find((x) => x.arxiv === id); title = b?.title || myTitles()[id] || `arXiv ${id}`; bucket = 'library'; path = `arxiv/${id}.pdf`; }
  else {
    const [{ data }, acc] = await Promise.all([sb.from('library_items').select('*').eq('id', id).maybeSingle(), loadAccess()]); if (gone(my)) return; if (!data) return viewNotFound(main);
    if (!canRead(data, acc)) {
      const r = reqState(data, acc);
      main.innerHTML = `${pagehead('Reader', esc(data.title))}<div class="card pad-lg empty">${I('lock', 30)}<h2 class="h2">You need permission to read this book</h2><p class="muted" style="max-width:52ch;margin:0 auto">It is a commercial book in the school library. ${!r ? 'Ask the head of school for access.' : r.status === 'pending' ? `You asked on ${shortDate(r.created_at)}; the answer will show here.` : r.status === 'declined' ? `Your request was declined${r.note ? `: “${esc(r.note)}”` : '.'}` : ''}</p><div class="row" style="justify-content:center;margin-top:var(--s4);gap:8px"><a class="btn line" href="#/library/books">Back to books</a>${r?.status === 'pending' ? '' : `<button class="btn" id="askacc">${I('send', 16)}${r ? 'Ask again' : 'Ask for access'}</button>`}</div></div>`;
      $('#askacc')?.addEventListener('click', () => requestSheet(data, acc, () => route()));
      return;
    }
    title = data.title; bucket = 'uploads'; path = data.storage_path;
  }
  main.innerHTML = `${pagehead('Reader', esc(title))}<div class="card pad-lg empty" id="rload"><span class="typing-dots"><i></i><i></i><i></i></span><p>Preparing your copy</p></div>`;
  try {
    if (kind === 'arxiv') await api('import', { arxiv: id });
    if (gone(my)) return;
    const { data: s, error } = await sb.storage.from(bucket).createSignedUrl(path, 3600);
    if (error) throw error;
    const { openPdf, renderPage, pageText } = await import('/js/reader.js');
    const doc = await openPdf(s.signedUrl);
    const docId = ref; const N = doc.numPages;
    const { data: rd } = await sb.from('reading').select('*').eq('user_id', S.user.id).eq('doc_id', docId).maybeSingle();
    if (gone(my)) return;
    const read = new Set(rd?.pages_read || []); let page = Math.min(rd?.page || 1, N), sinceCheck = [];
    main.innerHTML = `${pagehead('Reader', esc(title), `${N} pages · <span id="rp">${read.size}</span> read`)}
      <div class="readerbar"><div class="rb"><button class="btn sm line" id="prev" aria-label="Previous page">${I('arrowLeft', 16)}</button><label class="sr" for="pg">Page</label><input id="pg" type="number" inputmode="numeric" min="1" max="${N}" value="${page}"><span class="muted">of ${N}</span><button class="btn sm line" id="next" aria-label="Next page">${I('arrow', 16)}</button></div><div class="rb"><button class="btn sm ghost" id="txtv" aria-pressed="false">Text view</button><button class="btn sm ghost zoom" id="zout" aria-label="Zoom out">${I('minus', 16)}</button><button class="btn sm ghost zoom" id="zin" aria-label="Zoom in">${I('plus', 16)}</button></div><div class="rb acts"><button class="btn sm" id="expl">Explain this page</button><button class="btn sm line" id="chk">Check me</button><button class="btn sm line" id="rqb">Research question</button><button class="btn sm line" id="fin">Final quiz</button></div></div>
      <div class="bar accent static"><i id="rbar" style="--w:${(read.size / N) * 100}%"></i></div>
      <div class="pagebox" id="pbox"><canvas id="cv" aria-hidden="true"></canvas></div><article id="ptext" class="prose ptext" hidden aria-live="polite"></article><div id="pmap"></div>`;
    const arx = kind === 'arxiv' ? id : null; const pm = arx ? paperMap(arx) : { first: [], next: [], similar: [], questions: [] };
    const mapList = (ids) => ids.map((x) => { const b = paperById(x); return `<a class="list-row" href="#/read/arxiv:${x}"><span class="ix">${I('file', 15)}</span><div class="grow"><div class="t">${esc(b.title)}</div><div class="muted small">${esc(b.authors)} · ${b.year} · ${TIERS.find((t) => t.id === tierOf(b)).title}</div></div>${I('chevron')}</a>`; }).join('');
    if (pm.first.length || pm.next.length || pm.similar.length) $('#pmap').innerHTML = `<div class="eyebrow" style="margin-top:var(--s7)">Where this paper sits</div><h2 class="h2" style="margin:8px 0 var(--s4)">Read before, read after</h2><div class="grid g3">${[['Read first', 'The ideas this paper builds on.', pm.first], ['Read next', 'Papers that built on this one.', pm.next], ['Similar ideas', 'Other papers on the same question.', pm.similar]].filter((c) => c[2].length).map(([h, d, ids]) => `<div><h3 class="h3" style="margin:0">${h}</h3><p class="muted small" style="margin:2px 0 8px">${d}</p>${mapList(ids)}</div>`).join('')}</div>`;
    const seen = (k) => { try { return localStorage.getItem(k); } catch { return null; } }, mark = (k) => { try { localStorage.setItem(k, '1'); } catch {} };
    // Your own uploads are private: automatic checks send page text to the AI provider only after a yes.
    let aiOk = kind !== 'up' || seen(`ai:${S.user.id}:${docId}`) === 'yes';
    const askAi = () => new Promise((done) => {
      if (aiOk) return done(true);
      const m = modal(`<h2 class="h2">Use Alan on this document?</h2><p>Page checks, research questions and the final quiz send the text of the pages you read to our AI provider, Groq, which writes the questions. This document is your private upload, so we ask first.</p><div class="row" style="margin-top:14px"><button class="btn" id="aiy">Yes, use Alan here</button><button class="btn line" id="ain">No, just let me read</button></div>`);
      $('#aiy', m).onclick = () => { aiOk = true; try { localStorage.setItem(`ai:${S.user.id}:${docId}`, 'yes'); } catch {} m.close(); done(true); };
      $('#ain', m).onclick = () => { m.close(); done(false); };
    });
    const pagesText = async (to) => { const a = Math.max(1, to - 5); const t = await Promise.all(Array.from({ length: to - a + 1 }, (_, i) => pageText(doc, a + i))); return t.map((x, i) => `[Page ${a + i}]\n${x}`).join('\n\n').slice(0, 9000); };
    const research = async (at, rq) => {
      const ctx = await pagesText(at); if (gone(my)) return;
      const known = pm.questions.map((r) => `- "${paperById(r.paper)?.title}" (${paperById(r.paper)?.year}) answered: ${r.q}`).join('\n');
      const m = modal(`<div class="eyebrow">Pages 1–${at} · Think like a researcher</div><h2 class="h2">What question could a researcher ask here?</h2><p class="muted">Researchers read looking for an assumption to test, a limit to push or a comparison nobody made. Write the question you would ask after these pages. Rough is fine.</p><form id="rqf"><label for="rqt">Your research question</label><textarea id="rqt" rows="3" placeholder="For example: does this still work when the data is small?"></textarea><div class="row" style="margin-top:12px"><button class="btn">Ask Alan to judge it</button><button type="button" class="btn line" id="rqidk">I don't know, show me</button><button type="button" class="btn ghost" id="rqx">Later</button></div></form><div id="rqo" style="margin-top:14px"></div>`, true);
      track('research_prompt', docId, { page: at });
      const reveal = () => rq ? `<div class="card flat" style="margin-top:12px"><div class="eyebrow">What a real researcher asked here</div><p style="margin:6px 0"><b>${esc(rq.q)}</b></p><p class="small" style="margin:0 0 10px;color:var(--ink-2)">${esc(rq.how)}</p><a class="list-row" href="#/read/arxiv:${rq.paper}"><span class="ix">${I('file', 15)}</span><div class="grow"><div class="t">${esc(paperById(rq.paper).title)}</div><div class="muted small">${esc(paperById(rq.paper).authors)} · ${paperById(rq.paper).year} · open it in the reader</div></div>${I('chevron')}</a></div>` : '';
      $('#rqx', m).onclick = () => m.close();
      $('#rqidk', m).onclick = async () => {
        track('research_idk', docId, { page: at });
        if (rq) { $('#rqo', m).innerHTML = reveal() + '<p class="muted small" style="margin-top:10px">Notice where the question came from: a claim on these pages that the authors assumed but did not test. Next checkpoint, try first.</p>'; return; }
        $('#rqo', m).innerHTML = '<div class="skeleton"></div>';
        try { const r = await api('alan', { mode: 'rqsuggest', context: ctx, level: levelOf() }); $('#rqo', m).innerHTML = `<div class="card flat prose">${md(r.text)}</div><p class="muted tiny">Alan's suggestions, not published work. Search Semantic Scholar to see what already exists.</p>`; }
        catch (e) { $('#rqo', m).innerHTML = `<p class="err">${esc(e.message)}</p>`; }
      };
      $('#rqf', m).onsubmit = async (e) => {
        e.preventDefault(); const q = $('#rqt', m).value.trim(); if (q.length < 8) return toast('Write your question first, even a rough one.');
        $('#rqo', m).innerHTML = '<div class="skeleton"></div>'; track('research_ask', docId, { page: at });
        try {
          const r = await api('alan', { mode: 'research', context: `Document: ${title}\n${known ? `KNOWN FOLLOW-UPS (real papers):\n${known}\n` : ''}\n${ctx}`, level: levelOf(), messages: [{ role: 'user', content: q }] });
          const d = r.data; const lbl = { strong: ['good', 'Strong question'], promising: ['amber', 'Promising'], 'needs-work': ['', 'Worth sharpening'] }[d.rating];
          const st = { studied: 'Already studied', 'partly-studied': 'Partly studied', 'possibly-open': 'Possibly open (Alan\'s guess)', unsure: 'Not sure yet' }[d.status];
          $('#rqo', m).innerHTML = `<div class="card flat"><div class="row" style="gap:6px"><span class="pill ${lbl[0]}">${lbl[1]}</span><span class="pill">${st}</span></div><p style="margin:10px 0 6px"><b>${esc(d.praise)}</b></p><p class="small" style="margin:0 0 8px">${esc(d.feedback)}</p>${d.sharper ? `<p class="small" style="margin:0 0 8px"><b>Sharper:</b> ${esc(d.sharper)}</p>` : ''}<p class="small" style="margin:0 0 8px">${esc(d.status_note)}</p><p class="small" style="margin:0"><b>Try this week:</b> ${esc(d.next_step)}</p><div class="row" style="margin-top:10px"><a class="btn sm line" target="_blank" rel="noopener" href="https://www.semanticscholar.org/search?q=${encodeURIComponent(q)}">${I('external', 14)}Search Semantic Scholar</a><a class="btn sm line" target="_blank" rel="noopener" href="https://scholar.google.com/scholar?q=${encodeURIComponent(q)}">${I('external', 14)}Google Scholar</a></div></div>${reveal()}`;
        } catch (er) { $('#rqo', m).innerHTML = `<p class="err">${esc(er.message)}</p>${reveal()}`; }
      };
    };
    const checkpoint = (n) => { const rq = pm.questions.find((r) => r.page === n) || (!pm.questions.length && n === 4 ? null : undefined); if (rq === undefined || seen(`rq:${docId}:${n}`)) return false; mark(`rq:${docId}:${n}`); research(n, rq); return true; };
    const finish = async () => {
      const ctx = (S.session.pages.filter((p) => p.doc === docId).map((p) => `[Page ${p.page}]\n${p.text}`).join('\n\n') || await pagesText(page)).slice(0, 12000); if (gone(my)) return;
      const m = modal(`<div class="eyebrow">${esc(title)}</div><h2 class="h2">Final check on this paper</h2><p class="muted">Five questions on the main ideas you read.</p><div id="fq"><div class="skeleton"></div></div><div id="fnext"></div><div class="row" style="margin-top:12px"><button class="btn ghost" id="fx">Close</button></div>`, true);
      $('#fx', m).onclick = () => m.close();
      try {
        const r = await alan('quiz', ctx, { n: 5 }); const qs = (r.data.questions || []).filter((q) => q.options?.length && q.options[q.answer] !== undefined);
        if (!qs.length) throw new Error('No questions');
        $('#fq', m).innerHTML = quizHTML(qs, 'fq');
        bindQuiz(m, qs, 'fq', async (score, total) => { await persist(() => sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: docId, kind: 'paper-final', score, total, details: { pages: read.size } }), 'your quiz result'); if (pm.next.length) $('#fnext', m).innerHTML = `<h3 class="h3" style="margin:16px 0 6px">Read next</h3>${mapList(pm.next.slice(0, 3))}`; });
      } catch (e) { $('#fq', m).innerHTML = `<p class="muted">Couldn't make questions right now (${esc(e.message)}).</p>`; }
    };
    let timer, text = '', zoom = 1;
    const save = () => persist(() => sb.from('reading').upsert({ user_id: S.user.id, doc_id: docId, page, pages_read: [...read], total_pages: N, updated_at: new Date().toISOString() }), 'your reading position');
    const show = async (to) => {
      const n = Math.max(1, Math.min(N, to)); page = n; $('#pg').value = n; clearTimeout(timer);
      const ok = await renderPage(doc, n, $('#cv'), Math.round(Math.min(900, main.clientWidth) * zoom));
      if (!ok || n !== page || gone(my)) return;
      const t = await pageText(doc, n); if (n !== page || gone(my)) return; text = t;
      $('#ptext').innerHTML = `<h2 class="h3">Page ${n} of ${N}</h2><p>${esc(t) || 'This page has no selectable text (it may be a scanned image).'}</p>`;
      setCtx(`doc:${docId}`, `${title}, page ${page}`, `Document: ${title}\nPage ${page} of ${N}:\n${text}`, kind === 'up' ? `ai:${S.user.id}:${docId}` : null);
      track('page_view', docId, { page }); save(); scrollTo({ top: 0 });
      timer = setTimeout(() => {
        if (gone(my) || n !== page || Date.now() - T.lastActive > 60000 || read.has(page)) return;
        read.add(page); sinceCheck.push({ page, text }); S.session.pages.push({ doc: docId, page, text: text.slice(0, 3000) });
        track('page_read', docId, { page }); $('#rp').textContent = read.size; $('#rbar').style.setProperty('--w', `${(read.size / N) * 100}%`); save();
        if (kind === 'up' && !aiOk) return; // private upload without a yes: just read
        if (page === N && N > 2) finish(); else if (!checkpoint(page) && sinceCheck.length >= 2 && text.length > 200) pageCheck();
      }, 20000);
    };
    const pageCheck = async () => {
      const batch = sinceCheck.splice(0); const ctx = batch.map((p) => `[Page ${p.page}]\n${p.text}`).join('\n\n').slice(0, 9000);
      const m = modal(`<div class="eyebrow">${batch.length > 1 ? 'Pages' : 'Page'} ${batch.map((p) => p.page).join(', ')}</div><h2 class="h2">Quick check</h2><p class="muted">Two short questions on what you just read.</p><div id="pq"><div class="skeleton"></div></div><div class="row" style="margin-top:12px"><button class="btn ghost" id="pskip">Skip for now</button></div>`, true);
      $('#pskip', m).onclick = () => { track('page_check_skipped', docId, { pages: batch.map((p) => p.page) }); m.close(); };
      try {
        const r = await alan('quiz', ctx, { n: 2 }); const qs = (r.data.questions || []).filter((q) => q.options?.length && q.options[q.answer] !== undefined);
        if (!qs.length) throw new Error('No questions');
        $('#pq', m).innerHTML = quizHTML(qs, 'pq');
        bindQuiz(m, qs, 'pq', async (score, total) => { $('#pskip', m).textContent = 'Continue reading'; await persist(() => sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: docId, kind: 'page-check', score, total, details: { pages: batch.map((p) => p.page) } }), 'your quiz result'); });
      } catch (e) { $('#pq', m).innerHTML = `<p class="muted">Couldn't make questions right now (${esc(e.message)}). Keep reading and we'll check next time.</p>`; }
    };
    $('#prev').onclick = () => show(page - 1); $('#next').onclick = () => show(page + 1);
    $('#zin').onclick = () => { zoom = Math.min(3, zoom + 0.25); show(page); };
    $('#zout').onclick = () => { zoom = Math.max(0.5, zoom - 0.25); show(page); };
    $('#txtv').onclick = (e) => { const on = $('#ptext').hidden; $('#ptext').hidden = !on; $('#pbox').hidden = on; e.currentTarget.setAttribute('aria-pressed', String(on)); };
    if (matchMedia('(max-width: 640px)').matches) { $('#ptext').hidden = false; $('#pbox').hidden = true; $('#txtv').setAttribute('aria-pressed', 'true'); }
    $('#pg').onchange = (e) => show(+e.target.value);
    $('#expl').onclick = () => openAlan(`Explain page ${page} simply: what it says, what each key term or symbol means, and why it matters.`, 'explain');
    $('#chk').onclick = async () => { if (!(await askAi())) return; sinceCheck = [{ page, text }]; pageCheck(); };
    $('#rqb').onclick = async () => { if (await askAi()) research(page, pm.questions.filter((r) => r.page <= page).pop() || null); };
    $('#fin').onclick = async () => { if (await askAi()) finish(); };
    if (kind === 'up' && !aiOk) setTimeout(() => askAi(), 1500);
    document.onkeydown = (e) => { if (!location.hash.startsWith('#/read/') || e.target.matches('input,textarea')) return; if (e.key === 'ArrowRight') show(page + 1); if (e.key === 'ArrowLeft') show(page - 1); };
    show(page);
  } catch (e) { if (gone(my) || !$('#rload')) return; $('#rload').innerHTML = `<p>Couldn't open this document: ${esc(e.message)}</p><button class="btn" data-reload>Try again</button>`; }
}

// ---------- insights ----------
let feedCache;
async function viewNews(main) {
  setCtx('news', 'Insights feed', 'The student is browsing the latest articles, papers and videos.');
  const mine = new Set(S.profile.interests || []);
  main.innerHTML = `${pagehead('Insights', 'What the field is publishing', 'The latest from MIT, Berkeley, Stanford, Harvard Data Science Review, Medium, arXiv and twelve YouTube channels, matched to your interests. Build-along shows project walk-throughs and end-to-end builds.')}
    <div class="seg" style="margin-bottom:14px">${['For you', 'Articles', 'Papers', 'Videos', 'Build-along'].map((t, i) => `<button data-t="${i}" class="${i ? '' : 'on'}">${t}</button>`).join('')}</div>
    <div class="chips" style="margin:0 0 var(--s5)">${Object.entries(DOMAINS).map(([k, v]) => `<button data-d="${k}" class="${mine.has(k) ? 'on' : ''}">${v}</button>`).join('')}</div><div id="feed" class="grid g3"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div>`;
  let tab = 0; const my = S.seq;
  try { feedCache = feedCache || (await api('feed')); if (gone(my)) return; } catch (e) { if (gone(my)) return; $('#feed').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  const draw = () => {
    let it = feedCache.items;
    if (tab === 0) it = it.filter((x) => x.tags.some((t) => mine.has(t))); else if (tab === 4) it = it.filter((x) => x.build); else it = it.filter((x) => x.kind === ['', 'article', 'paper', 'video'][tab]);
    if (tab && mine.size) it = it.filter((x) => !x.tags.length || x.tags.some((t) => mine.has(t)));
    $('#feed').innerHTML = it.slice(0, 42).map((x, i) => `<div class="card feed-card">${x.videoId ? `<div class="thumb" style="background-image:url(https://i.ytimg.com/vi/${esc(x.videoId)}/hqdefault.jpg)"></div>` : ''}<span class="eyebrow">${esc(x.source)}${x.date ? ' · ' + new Date(x.date).toLocaleDateString() : ''}</span><h3><a href="${esc(x.link)}" target="_blank" rel="noopener noreferrer">${esc(x.title)}</a></h3><p class="small muted" style="margin:0">${esc(x.summary.slice(0, 200))}${x.summary.length > 200 ? '…' : ''}</p><div class="chip-row">${x.tags.slice(0, 3).map((t) => `<span class="tag">${DOMAINS[t]}</span>`).join('')}</div><div class="row" style="margin-top:auto"><button class="btn sm line" data-ins="${i}">Alan's take</button>${x.videoId ? `<a class="btn sm" href="#/video/${esc(x.videoId)}">${I('play', 15)}Study it</a>` : ''}</div><div class="ins small"></div></div>`).join('') || `<div class="empty"><p>Nothing here for your interests yet. Pick more topics above.</p></div>`;
    $$('[data-ins]').forEach((b) => b.onclick = async () => { const x = it[+b.dataset.ins]; const box = b.closest('.card').querySelector('.ins'); box.innerHTML = '<span class="typing-dots"><i></i><i></i><i></i></span>'; track('insight', x.link); try { const r = await alan('insight', `Title: ${x.title}\nSource: ${x.source}\nSummary: ${x.summary}\nStudent interests: ${[...mine].map((k) => DOMAINS[k]).join(', ')}`); box.innerHTML = md(r.text); } catch (e) { box.textContent = e.message; } });
  };
  $$('[data-t]').forEach((b) => b.onclick = () => { tab = +b.dataset.t; $$('[data-t]').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $$('[data-d]').forEach((b) => b.onclick = async () => { mine.has(b.dataset.d) ? mine.delete(b.dataset.d) : mine.add(b.dataset.d); b.classList.toggle('on'); draw(); S.profile.interests = [...mine]; await sb.from('profiles').update({ interests: [...mine] }).eq('id', S.user.id); });
  draw();
}

// ---- Video Lab: transcript parsing and chapter detection ported from the yt-chapters / claude-youtube skills (MIT). ----
function parseTranscript(raw) {
  const cues = []; const ts = (s) => { const p = s.replace(',', '.').split(':').map(Number); return p.length === 3 ? p[0] * 3600 + p[1] * 60 + p[2] : p[0] * 60 + p[1]; };
  const re = /(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})[^\n]*\n([\s\S]*?)(?=\n\s*\n|$)/g; let m;
  while ((m = re.exec(raw))) { const t = m[3].replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim(); if (t && cues[cues.length - 1]?.[2] !== t) cues.push([ts(m[1]), ts(m[2]), t]); }
  if (cues.length) return cues;
  const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean); let cur = null;
  for (const l of lines) { const mm = l.match(/^(\d{1,2}:\d{2}(?::\d{2})?)\s*(.*)$/); if (mm) { cur = [ts(mm[1]), 0, mm[2]]; cues.push(cur); } else if (cur) cur[2] += ' ' + l; }
  cues.forEach((c, i) => { c[1] = cues[i + 1]?.[0] ?? c[0] + 5; });
  return cues;
}
function chapters(cues, target = 7) {
  const STOP = new Set('the a an of for to in on and or is are was were be been with this that it as at by from you your we our they them but so if then than there here what which who how when where why not just really very like about into over out up can could will would should have has had get got make made going one two'.split(' '));
  const kw = (t) => new Set((t.toLowerCase().match(/[a-z']{4,}/g) || []).filter((w) => !STOP.has(w)));
  const dur = cues[cues.length - 1][1], cand = [];
  for (let i = 1; i < cues.length; i++) { const gap = cues[i][0] - cues[i - 1][1]; const kb = kw(cues.slice(Math.max(0, i - 12), i).map((c) => c[2]).join(' ')), ka = kw(cues.slice(i, i + 12).map((c) => c[2]).join(' ')); const u = new Set([...kb, ...ka]); const inter = [...kb].filter((w) => ka.has(w)).length; cand.push([gap * 1.6 + (u.size ? 1 - inter / u.size : 0) * 3.2, cues[i][0]]); }
  cand.sort((a, b) => b[0] - a[0]); const picked = [0];
  for (const [, t] of cand) { if (picked.length >= target) break; if (picked.every((p) => Math.abs(t - p) >= Math.max(10, dur / 40)) && dur - t >= 10) picked.push(t); }
  picked.sort((a, b) => a - b);
  return picked.map((t, n) => ({ t, text: cues.filter((c) => c[0] >= t && c[0] < (picked[n + 1] ?? dur + 1)).map((c) => c[2]).join(' ') }));
}
const mmss = (t) => { t = Math.floor(t); const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60; return h ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : `${m}:${String(s).padStart(2, '0')}`; };
function viewVideo(main, vid = '') {
  setCtx('video', 'Video Lab', 'The student is in the Video Lab.');
  main.innerHTML = `${pagehead('Video Lab', 'Study any lecture', 'Paste a YouTube link and its transcript: you get chapters, Alan\'s analysis mapped to your courses, and a quiz.')}
    <div class="grid g2"><div class="card"><label for="vu" style="margin-top:0">YouTube link</label><div class="row"><input id="vu" placeholder="https://www.youtube.com/watch?v=" value="${vid ? `https://www.youtube.com/watch?v=${esc(vid)}` : ''}" style="flex:1"><button class="btn line" id="vload">Load</button></div><div id="vplayer" style="margin-top:12px"></div></div>
    <div class="card"><label for="vt" style="margin-top:0">Transcript</label><textarea id="vt" rows="9" placeholder="On YouTube: the three dots under the video, Show transcript, then select all and paste here. Or upload a .vtt or .srt file."></textarea><div class="row" style="margin-top:8px"><input type="file" id="vf" aria-label="Transcript file" accept=".vtt,.srt,.txt" style="flex:1"><button class="btn" id="vgo">Analyse with Alan</button></div></div></div>
    <div id="vout" style="margin-top:22px"></div>`;
  const embed = (id) => { $('#vplayer').innerHTML = `<iframe class="yt" src="https://www.youtube-nocookie.com/embed/${esc(id)}?enablejsapi=1" title="YouTube video" allow="encrypted-media; picture-in-picture" allowfullscreen></iframe>`; track('video_open', id); };
  const idOf = (u) => (u.match(/(?:v=|youtu\.be\/|shorts\/|embed\/)([\w-]{11})/) || [])[1] || (/^[\w-]{11}$/.test(u) ? u : null);
  if (vid) embed(vid);
  $('#vload').onclick = () => { const id = idOf($('#vu').value.trim()); id ? embed(id) : toast('That does not look like a YouTube link.'); };
  $('#vf').onchange = async (e) => { const f = e.target.files[0]; if (f) $('#vt').value = await f.text(); };
  $('#vgo').onclick = async () => {
    const raw = $('#vt').value.trim(); if (raw.length < 200) return toast('Paste the transcript first, at least a few lines.');
    const cues = parseTranscript(raw); const id = idOf($('#vu').value.trim());
    const ch = cues.length >= 6 ? chapters(cues) : [];
    const text = cues.length ? cues.map((c) => `[${mmss(c[0])}] ${c[2]}`).join('\n') : raw;
    setCtx(`video:${id || 'pasted'}`, 'Video transcript', `Video transcript:\n${text}`.slice(0, 20000));
    $('#vout').innerHTML = `<div class="grid g2"><div class="card"><h3 class="h3">Chapters</h3>${ch.length ? ch.map((c) => `<button class="list-row" style="width:100%;background:none;border-left:0;border-right:0;border-bottom:0;cursor:pointer;text-align:left" data-seek="${Math.floor(c.t)}"><b style="min-width:60px">${mmss(c.t)}</b><span class="small muted">${esc(c.text.slice(0, 110))}…</span></button>`).join('') : '<p class="muted small">Paste a transcript with timestamps to get chapters.</p>'}</div><div class="card"><h3 class="h3">Alan's analysis</h3><div id="van"><span class="typing-dots"><i></i><i></i><i></i></span></div></div></div><h2 class="h2" style="margin-top:var(--s6)">Quiz on this video</h2><div id="vq"><div class="skeleton"></div></div>`;
    $$('[data-seek]').forEach((d) => d.onclick = () => { if (id) $('#vplayer').innerHTML = `<iframe class="yt" src="https://www.youtube-nocookie.com/embed/${esc(id)}?start=${d.dataset.seek}&autoplay=1" title="YouTube video" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen></iframe>`; });
    track('video_analyze', id);
    const course = ALL_MODULES.map((m) => `${m.id}: ${m.title}`).join('\n');
    alan('chat', `Video transcript (timestamps in brackets):\n${text.slice(0, 16000)}\n\nCourse modules:\n${course}`, { messages: [{ role: 'user', content: 'Analyse this lecture for me: 1) a 5-sentence summary, 2) the key concepts with the timestamp where each is explained, 3) which of our course modules (give their ids and titles) it connects to, 4) anything it gets wrong or oversimplifies, 5) what to study next.' }] })
      .then((r) => { $('#van').innerHTML = md(r.text); }).catch((e) => { $('#van').textContent = e.message; });
    alan('quiz', text.slice(0, 12000), { n: 5 }).then((r) => { const qs = (r.data.questions || []).filter((q) => q.options?.[q.answer] !== undefined); $('#vq').innerHTML = quizHTML(qs, 'vq'); bindQuiz(main, qs, 'vq', (s, t) => persist(() => sb.from('quiz_attempts').insert({ user_id: S.user.id, ref: `video:${id || 'pasted'}`, kind: 'video', score: s, total: t }), 'your quiz result')); }).catch((e) => { $('#vq').textContent = e.message; });
  };
}

function viewLab(main) {
  const starter = '# Free coding space. Python runs right in your browser.\nimport numpy as np\n\ndef sigmoid(z):\n    return 1 / (1 + np.exp(-z))\n\nfor z in [-4, -1, 0, 1, 4]:\n    print(z, round(float(sigmoid(z)), 3))\n';
  main.innerHTML = `${pagehead('Code Lab', 'Write and run Python', 'numpy, pandas and scikit-learn load automatically when you import them. The first run takes a few seconds.')}
    <div class="lab"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>scratch.py<span style="margin-left:auto">saved to your account</span></div><textarea class="editor" id="code" spellcheck="false" style="min-height:380px" aria-label="Python code">${esc(starter)}</textarea>
    <div class="actions"><button class="btn amber sm" id="run">${I('play', 16)}Run</button><button class="btn sm" style="background:var(--night-2)" id="stuck">Ask Alan about my code</button><button class="btn sm ghost" style="color:var(--night-muted)" id="reset">Reset</button></div><div class="out" id="out" aria-live="polite">Output appears here.</div></div>`;
  const code = $('#code');
  const v = getCode('lab'); if (v != null) code.value = v; loadCode(['lab']).then(() => { const r = codeMem.get('lab'); if (r != null && !code.dataset.touched) code.value = r; }).catch(() => {});
  code.onkeydown = (e) => { if (e.key === 'Escape') { $('#run').focus(); return; } if (e.key === 'Tab') { e.preventDefault(); code.setRangeText('    ', code.selectionStart, code.selectionEnd, 'end'); } };
  code.oninput = () => { code.dataset.touched = '1'; putCode('lab', code.value); };
  $('#reset').onclick = () => { code.value = starter; code.oninput(); };
  $('#run').onclick = async () => { const out = $('#out'); const { runPython } = await import('/js/py.js'); busy($('#run'), true); const r = await runPython(code.value, { onStatus: (s) => (out.textContent = s), timeout: 20000, packages: true }); busy($('#run'), false); out.textContent = r.out || '(no output)'; out.className = `out ${r.ok ? '' : 'err'}`; S.lastRun = r; track('lab_run', null, { ok: r.ok }); };
  setCtx('lab', 'Code Lab', () => `STUDENT CODE:\n${code.value}\n\nLAST OUTPUT:\n${S.lastRun?.out || '(not run yet)'}`);
  $('#stuck').onclick = () => { openAlan('Review my code: is it correct, what would you improve, and explain any error.', 'stuck'); };
}

async function viewProgress(main) {
  setCtx('progress', 'My progress', '');
  const my = S.seq;
  main.innerHTML = `${pagehead('Progress', 'Everything you have studied')}
    <div class="kv card flat" style="grid-template-columns:repeat(4,minmax(0,1fr))" id="kpis"><div><div class="num" id="pst">0</div><div class="muted small">Day streak</div></div><div><div class="num" id="ptoday">0<small>min</small></div><div class="muted small">Today</div></div><div><div class="num" id="pweek">0<small>h</small></div><div class="muted small">This week</div></div><div><div class="num" id="pqa">0<small>%</small></div><div class="muted small">Quiz average</div></div></div>
    <div class="card" style="margin-top:var(--s5)"><div class="row between"><h3 class="h3" style="margin:0">Study time, last 14 days</h3><span class="muted small">Active minutes only</span></div><div class="weekbars" id="days" style="height:140px;margin-top:16px"></div></div>
    <div class="grid g2" style="margin-top:var(--s5)"><div class="card"><h3 class="h3">Tracks</h3>${COURSES.map((c) => { const p = courseProgress(c.id); return `<div style="margin:16px 0"><div class="row between"><span>${esc(c.title)}</span><span class="small muted">${p.done} of ${p.total}</span></div><div class="bar accent" style="margin-top:8px"><i style="--w:${p.pct}%"></i></div></div>`; }).join('')}</div>
    <div class="card"><h3 class="h3">Reading</h3><div id="preads" class="small"><div class="skeleton"></div></div></div></div>
    <div class="card" style="margin-top:var(--s5)"><h3 class="h3">Recent quizzes and exercises</h3><table class="data"><thead><tr><th>Type</th><th>What</th><th>Score</th></tr></thead><tbody id="pq"><tr><td colspan="3"><div class="skeleton"></div></td></tr></tbody></table></div>`;
  const [act, { data: qa }, { data: rd }] = await Promise.all([activity(), sb.from('quiz_attempts').select('*').eq('user_id', S.user.id).order('created_at', { ascending: false }).limit(30), sb.from('reading').select('*').eq('user_id', S.user.id).order('updated_at', { ascending: false })]);
  if (gone(my)) return;
  setCount('#pst', act.streak); setCount('#ptoday', Math.round(act.today / 60), 'min'); setCount('#pweek', (act.week / 3600).toFixed(1), 'h');
  const scored = (qa || []).filter((q) => q.total && q.kind !== 'practice'); setCount('#pqa', scored.length ? Math.round((scored.reduce((s, q) => s + q.score / q.total, 0) / scored.length) * 100) : 0, '%');
  $('#days').innerHTML = weekbars(act.last14); requestAnimationFrame(() => $('#days').classList.add('in'));
  const name = (ref) => moduleById(ref)?.title || LIBRARY.find((b) => `arxiv:${b.arxiv}` === ref)?.title || (ref.startsWith('proj-') ? `Project step ${ref.split(':')[1]}` : ref);
  $('#pq').innerHTML = (qa || []).map((q) => `<tr><td><span class="tag">${esc(q.kind)}</span></td><td>${esc(name(q.ref))}</td><td><b>${q.score}/${q.total}</b></td></tr>`).join('') || '<tr><td colspan="3" class="muted">No quizzes yet.</td></tr>';
  $('#preads').innerHTML = (rd || []).map((r) => { const b = LIBRARY.find((x) => `arxiv:${x.arxiv}` === r.doc_id); const pct = r.total_pages ? Math.round((r.pages_read.length / r.total_pages) * 100) : 0; return `<a class="list-row" href="#/read/${esc(r.doc_id)}"><div class="grow"><div class="t">${esc(b?.title || 'Uploaded document')}</div><div class="bar static" style="margin:8px 0"><i style="--w:${pct}%"></i></div><div class="muted">${r.pages_read.length} of ${r.total_pages || '?'} pages · at page ${r.page}</div></div></a>`; }).join('') || '<p class="muted">Nothing read yet.</p>';
}

function viewProfile(main) {
  setCtx('general', 'Profile', '');
  const mine = new Set(S.profile.interests || []);
  main.innerHTML = `${pagehead('Account', 'Profile and preferences')}<div class="grid g2"><div class="card pad-lg"><label for="dn" style="margin-top:0">Display name</label><input id="dn" value="${esc(S.profile.display_name)}"><label for="lv">Explain things to me at this level</label><select id="lv">${['beginner', 'intermediate', 'advanced', 'expert'].map((l) => `<option ${l === levelOf() ? 'selected' : ''}>${l}</option>`).join('')}</select><label>Interests</label><div class="chips">${Object.entries(DOMAINS).map(([k, v]) => `<button type="button" data-d="${k}" class="${mine.has(k) ? 'on' : ''}">${v}</button>`).join('')}</div><div class="row" style="margin-top:20px"><button class="btn" id="save">Save</button></div>
      <h3 class="h3" style="margin-top:28px">Change password</h3><form id="pwf" autocomplete="on"><input type="text" name="username" autocomplete="username" value="${esc(S.profile.username || '')}" hidden><label for="pw1">New password (at least 8 characters)</label><input id="pw1" type="password" autocomplete="new-password" minlength="8" required><label for="pw2">Type it again</label><input id="pw2" type="password" autocomplete="new-password" minlength="8" required><button class="btn line" style="margin-top:12px">Change password</button></form><p class="muted small">Forgot it later? Your teacher can set a temporary one for you.</p></div>
    <div class="card pad-lg"><h3 class="h3">Install on your phone</h3><p class="small muted">Android (Chrome): menu, then <b>Install app</b>. iPhone (Safari): Share, then <b>Add to Home Screen</b>.</p><h3 class="h3" style="margin-top:22px">Privacy</h3><p class="small muted">We record study time (active minutes only, paused when you're idle), lessons and pages you read, quiz results and your conversations with Alan, to show your progress and personalise help. Your teacher sees a progress summary (lessons, time, quiz average), never your conversations. When you use Alan, your question and the text you're looking at go to our AI provider, Groq, to produce the answer; for your own uploads we ask first. Alan's answers are generated by an AI model and can be wrong; check important facts against your reading list.</p><button class="btn line" id="out">${I('logout', 16)}Sign out</button></div></div>`;
  $$('[data-d]').forEach((b) => b.onclick = () => { mine.has(b.dataset.d) ? mine.delete(b.dataset.d) : mine.add(b.dataset.d); b.classList.toggle('on'); });
  $('#save').onclick = async () => { const upd = { display_name: $('#dn').value.trim().slice(0, 60), level: $('#lv').value, interests: [...mine] }; const { error } = await sb.from('profiles').update(upd).eq('id', S.user.id); if (error) return toast(error.message); Object.assign(S.profile, upd); toast('Saved.'); };
  $('#out').onclick = signOut;
  $('#pwf').onsubmit = async (e) => {
    e.preventDefault(); const a = $('#pw1').value, b = $('#pw2').value;
    if (a.length < 8) return toast('Use at least 8 characters.'); if (a !== b) return toast('The two passwords are different.');
    const { error } = await sb.auth.updateUser({ password: a });
    if (error) return toast(`Couldn't change it: ${error.message}`);
    $('#pwf').reset(); toast('Password changed.');
  };
}

// Admin: who may read which restricted book. Requests (approve or decline with a note), People (grant or take back
// books one person at a time) and Books (mark each shared book open or restricted). Nothing here deletes a book or an account.
async function viewAccess(main, tab) {
  tab = ['requests', 'people', 'books'].includes(tab) ? tab : 'requests';
  if (S.profile.role !== 'admin') return viewNotFound(main);
  const my = S.seq;
  main.innerHTML = `${pagehead('Book access', 'Decide who reads the commercial books')}<div class="skeleton" style="min-height:300px"></div>`;
  const [{ data: books }, { data: people }, { data: reqs }, { data: grants }] = await Promise.all([
    sb.from('library_items').select('id,title,course,level,kind,access,is_public').eq('is_public', true).order('title'),
    sb.from('profiles').select('id,username,display_name,role').order('username'),
    sb.from('book_requests').select('*').order('created_at', { ascending: false }).limit(300),
    sb.from('book_grants').select('item_id,user_id')]);
  if (gone(my)) return;
  const B = new Map((books || []).map((b) => [b.id, b])), U = new Map((people || []).map((u) => [u.id, u]));
  const G = new Set((grants || []).map((g) => `${g.item_id}:${g.user_id}`));
  const restricted = (books || []).filter((b) => b.access === 'restricted');
  const who = (id) => { const u = U.get(id); return u ? `${esc(u.display_name || u.username)} <span class="muted small">@${esc(u.username)}</span>` : 'Deleted account'; };
  const pending = (reqs || []).filter((r) => r.status === 'pending');
  main.innerHTML = `${pagehead('Book access', 'Decide who reads the commercial books')}
    <p class="muted" style="max-width:70ch;margin:0 0 var(--s5)">Open books are readable by every student. Restricted books stay listed and searchable, but open only for the people you allow here or by approving their request. Nothing on this page deletes a book or an account.</p>
    <div class="seg" id="atab" role="tablist" style="margin-bottom:var(--s5)">${[['requests', `Requests${pending.length ? ` (${pending.length})` : ''}`], ['people', 'People'], ['books', `Books (${restricted.length} restricted)`]].map(([k, t]) => `<button role="tab" data-t="${k}" aria-selected="${k === tab}" class="${k === tab ? 'on' : ''}">${t}</button>`).join('')}</div>
    <section data-p="requests">${(reqs || []).length ? (reqs || []).map((r) => `<div class="card flat req" data-id="${r.id}" style="margin-bottom:var(--s3)">
        <div class="row between" style="align-items:flex-start;gap:12px"><div><div>${who(r.user_id)}</div><div class="h3" style="margin:4px 0 0;font-family:var(--serif);font-weight:400">${esc(B.get(r.item_id)?.title || 'A book that is no longer shared')}</div></div><span class="pill ${r.status === 'approved' ? 'good' : r.status === 'declined' ? 'amber' : 'accent'}">${r.status === 'pending' ? `Asked ${shortDate(r.created_at)}` : `${r.status === 'approved' ? 'Approved' : 'Declined'} ${shortDate(r.decided_at || r.created_at)}`}</span></div>
        ${r.message ? `<p class="small" style="margin:10px 0 0">“${esc(r.message)}”</p>` : ''}
        ${r.status === 'pending' ? `<label class="small" for="n${r.id}" style="display:block;margin:12px 0 6px">Note to the student <span class="muted">(optional, they will see it)</span></label><textarea id="n${r.id}" rows="2" maxlength="500" placeholder="For example: approved for the RNN lesson; read chapters 9 and 10."></textarea>
          <div class="row" style="justify-content:flex-end;gap:8px;margin-top:10px"><button class="btn line" data-dec="declined">Decline</button><button class="btn" data-dec="approved">${I('check', 16)}Approve</button></div>`
          : r.note ? `<p class="small muted" style="margin:8px 0 0">Your note: “${esc(r.note)}”</p>` : ''}</div>`).join('') : '<div class="empty card flat"><p>No requests yet. When a student asks for a restricted book, it appears here.</p></div>'}</section>
    <section data-p="people" hidden><label for="pq" class="small">Student</label><input id="pq" list="plist" placeholder="Type a name or username" autocomplete="off" style="max-width:420px"><datalist id="plist">${(people || []).map((u) => `<option value="@${esc(u.username)}">${esc(u.display_name || '')}</option>`).join('')}</datalist><div id="pbooks" style="margin-top:var(--s5)"><p class="muted">Choose a student to see which restricted books they can read.</p></div></section>
    <section data-p="books" hidden><label class="search-field" for="aq">${I('search', 18)}<input id="aq" type="search" placeholder="Search shared books" autocomplete="off"></label><div id="ablist"></div></section>`;
  const show = (t) => { $$('#atab button').forEach((x) => { x.classList.toggle('on', x.dataset.t === t); x.setAttribute('aria-selected', x.dataset.t === t); }); $$('section[data-p]', main).forEach((x) => { x.hidden = x.dataset.p !== t; }); history.replaceState(null, '', `#/access/${t}`); };
  $$('#atab button').forEach((b) => b.onclick = () => show(b.dataset.t)); show(tab);
  // Requests
  $$('.req [data-dec]').forEach((b) => b.onclick = async () => {
    const card = b.closest('.req'), id = card.dataset.id, note = $(`#n${id}`, card).value.trim().slice(0, 500) || null;
    $$('button', card).forEach((x) => busy(x, x === b));
    const ok = await persist(() => sb.from('book_requests').update({ status: b.dataset.dec, note }).eq('id', id), 'Could not save the answer');
    if (ok) { toast(b.dataset.dec === 'approved' ? 'Approved: the student can read it now.' : 'Declined. The student will see your note.'); route(); } else $$('button', card).forEach((x) => busy(x, false));
  });
  // People
  const drawPerson = () => {
    const name = $('#pq').value.trim().replace(/^@/, '').toLowerCase();
    const u = (people || []).find((x) => x.username.toLowerCase() === name || (x.display_name || '').toLowerCase() === name);
    if (!u) { $('#pbooks').innerHTML = name ? '<p class="muted">No student with that name. Pick one from the list.</p>' : '<p class="muted">Choose a student to see which restricted books they can read.</p>'; return; }
    if (u.role === 'admin') { $('#pbooks').innerHTML = `<p class="muted">${who(u.id)} is an admin and can read every book.</p>`; return; }
    const n = restricted.filter((b) => G.has(`${b.id}:${u.id}`)).length;
    $('#pbooks').innerHTML = `<p style="margin:0 0 var(--s3)">${who(u.id)} can read <b id="pn">${n}</b> of ${restricted.length} restricted books.</p>${COURSES.map((c) => { const bs = restricted.filter((b) => b.course === c.id); return bs.length ? `<details class="card flat" style="margin:0 0 var(--s3)" open><summary class="h3" style="margin:0">${esc(c.title)}</summary>${bs.map((b) => `<label class="list-row" style="cursor:pointer"><input type="checkbox" data-g="${b.id}" ${G.has(`${b.id}:${u.id}`) ? 'checked' : ''} style="width:auto;min-height:0"><div class="grow"><div class="t">${esc(b.title)}</div><div class="muted small">${['', 'Beginner', 'Beginner', 'Intermediate', 'Master', 'Master'][b.level || 1]}</div></div></label>`).join('')}</details>` : ''; }).join('') || '<p class="muted">No restricted books yet. Mark some under Books.</p>'}`;
    $$('[data-g]', $('#pbooks')).forEach((x) => x.onchange = async () => {
      const key = `${x.dataset.g}:${u.id}`; x.disabled = true;
      const ok = x.checked ? await persist(() => sb.from('book_grants').insert({ item_id: x.dataset.g, user_id: u.id, granted_by: S.user.id }), 'Could not allow the book')
        : await persist(() => sb.from('book_grants').delete().eq('item_id', x.dataset.g).eq('user_id', u.id), 'Could not take the book back');
      x.disabled = false;
      if (!ok) { x.checked = !x.checked; return; }
      x.checked ? G.add(key) : G.delete(key); $('#pn').textContent = restricted.filter((b) => G.has(`${b.id}:${u.id}`)).length;
    });
  };
  $('#pq').oninput = drawPerson;
  // Books
  const drawBooksAdmin = () => {
    const q = flat($('#aq').value).split(' ').filter(Boolean);
    const list = (books || []).filter((b) => q.every((k) => flat(b.title).includes(k)));
    $('#ablist').innerHTML = list.map((b) => `<div class="list-row"><div class="grow"><div class="t">${esc(b.title)}</div><div class="muted small">${esc(courseById(b.course)?.title || '')}${b.kind === 'article' ? ' · notes' : ''}</div></div><select data-acc="${b.id}" aria-label="Access for ${esc(b.title)}" style="width:auto"><option value="open" ${b.access !== 'restricted' ? 'selected' : ''}>Open to all</option><option value="restricted" ${b.access === 'restricted' ? 'selected' : ''}>Restricted</option></select></div>`).join('') || '<p class="muted">No shared book matches.</p>';
    $$('[data-acc]').forEach((x) => x.onchange = async () => {
      const b = B.get(x.dataset.acc), prev = b.access; x.disabled = true;
      const ok = await persist(() => sb.from('library_items').update({ access: x.value }).eq('id', b.id), 'Could not change access');
      x.disabled = false; if (!ok) { x.value = prev; return; }
      b.access = x.value; restricted.splice(0, restricted.length, ...(books || []).filter((k) => k.access === 'restricted'));
      $('#atab [data-t=books]').textContent = `Books (${restricted.length} restricted)`; toast(x.value === 'restricted' ? 'Restricted: only people you allow can open it.' : 'Open: every student can read it.');
    });
  };
  $('#aq').oninput = drawBooksAdmin; drawBooksAdmin();
}

async function viewAdmin(main) {
  if (S.profile.role !== 'admin') return viewNotFound(main);
  main.innerHTML = `${pagehead('School', 'Every student at a glance')}<div class="card" style="overflow:auto"><table class="data" id="tbl"><caption class="sr">Students</caption><thead><tr>${['Student', 'Joined', 'Lessons done', 'Active time', 'Quiz average', 'Last seen', ''].map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead><tbody><tr><td colspan="7"><div class="skeleton"></div></td></tr></tbody></table></div>`;
  const { data, error } = await sb.from('student_overview').select('*').order('last_seen', { ascending: false, nullsFirst: false });
  $('#tbl tbody').innerHTML = error ? `<tr><td colspan="6" class="err">${esc(error.message)}</td></tr>` : data.map((s) => `<tr>${[`<b>${esc(s.display_name)}</b><div class="muted small">@${esc(s.username)}</div>`, new Date(s.created_at).toLocaleDateString(), s.lessons_done, fmtMin(s.active_seconds || 0), s.avg_quiz != null ? `${s.avg_quiz}%` : '–', s.last_seen ? new Date(s.last_seen).toLocaleString() : 'never', `<button class="btn sm line" data-reset="${esc(s.id)}" data-who="${esc(s.username)}">Reset password</button>`].map((v) => `<td>${v}</td>`).join('')}</tr>`).join('');
  $$('[data-reset]').forEach((b) => b.onclick = () => {
    const m = modal(`<h2 class="h2">Temporary password for @${esc(b.dataset.who)}</h2><p class="muted">Give it to the student in person and ask them to change it under Profile.</p><form id="rpf"><label for="rpw">Temporary password (8+ characters)</label><input id="rpw" type="text" minlength="8" autocomplete="off" required><div class="row" style="margin-top:12px"><button class="btn">Set password</button><button type="button" class="btn ghost" id="rpx">Cancel</button></div></form>`);
    $('#rpx', m).onclick = () => m.close();
    $('#rpf', m).onsubmit = async (e) => { e.preventDefault(); try { await api('admin-reset', { userId: b.dataset.reset, password: $('#rpw', m).value }); m.close(); toast('Password reset.'); } catch (er) { toast(er.message); } };
  });
}

function viewNotFound(main) { main.innerHTML = `<div class="empty"><h1 class="h1">Page not found</h1><a class="btn" href="#/home">Go home</a></div>`; }

// ---------- router ----------
async function route() {
  const root = $('#app'); const [, name = 'home', arg] = location.hash.match(/^#\/([\w-]+)\/?(.*)$/) || [];
  if (!S.user) { if (!$('.lp', root)) viewLanding(root); else if (name === 'login') authSheet('in'); else if (name === 'signup') authSheet('up'); return; }
  const main = shell(root); const my = ++S.seq; S.lastRun = null;
  const tab = { course: 'courses', lesson: 'courses', study: 'courses', major: 'courses', read: 'library', project: 'projects' }[name] || name;
  $$('[data-r]').forEach((a) => { a.classList.toggle('on', a.dataset.r === tab); if (a.dataset.r === tab) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  document.onkeydown = null; window.onpopstate = null; $('#panel')?.classList.remove('open'); $$('dialog.sheet').forEach((d) => d.close());
  document.title = `${{ home: 'Home', courses: 'Courses', course: 'Course', lesson: moduleById(arg)?.title || 'Lesson', study: 'Lesson', major: 'Project', projects: 'Projects', project: 'Project', library: 'Library', read: 'Reader', news: 'Insights', video: 'Video Lab', lab: 'Code Lab', progress: 'Progress', profile: 'Profile', admin: 'School', access: 'Book access' }[name] || 'Not found'} · Alan Academy`; $('#readprog').style.width = '0';
  track('page_view', `#/${name}${arg ? '/' + arg : ''}`);
  const views = { home: viewHome, courses: viewCourses, course: viewCourse, lesson: viewLesson, study: viewStudy, major: (m, a) => viewMajor(m, a, MA), projects: viewProjects, project: viewProject, library: viewLibrary, read: viewRead, news: viewNews, video: viewVideo, lab: viewLab, progress: viewProgress, profile: viewProfile, admin: viewAdmin, access: viewAccess };
  let a; try { a = decodeURIComponent(arg || ''); } catch { a = null; }
  main.classList.remove('page-in'); void main.offsetWidth; main.classList.add('page-in');
  scrollTo({ top: 0 });
  await (a === null ? viewNotFound : views[name] || viewNotFound)(main, a);
  if (gone(my)) return;
  main.focus({ preventScroll: true });
  const started = await pythonStarted(); if (gone(my)) return;
  if (started && (name === 'lesson' || (name === 'study' && !studyList((await studyMap()).pf).some((x) => x[2] === a)))) finishFirst(MA);
  syncReminder(MA, started).catch(() => {});
}
addEventListener('hashchange', route);
document.addEventListener('click', (e) => { if (e.target.closest('[data-reload]')) location.reload(); });

(async function boot() {
  if (!CFG.supabaseUrl) { $('#app').innerHTML = '<div class="empty"><h2>Not configured</h2><p>Create config.js with your Supabase URL and anon key (see README).</p></div>'; return; }
  const { data: { session } } = await sb.auth.getSession();
  if (session) {
    S.user = session.user;
    for (let i = 0; i < 3 && !S.profile; i++) { await loadProfile().catch(() => {}); if (!S.profile) await new Promise((r) => setTimeout(r, 1200)); }
    if (!S.profile) {
      const { error } = await sb.auth.getUser();
      if (error?.status === 401 || error?.status === 403) { await sb.auth.signOut(); S.user = null; }
      else { $('#app').innerHTML = '<div class="empty"><h2>Can\'t reach Alan Academy</h2><p>Check your connection and try again. You are still signed in.</p><button class="btn" data-reload>Try again</button></div>'; return; }
    }
  }
  sb.auth.onAuthStateChange((ev) => { if (ev === 'SIGNED_OUT' && S.user) { S.user = null; location.hash = '#/'; location.reload(); } });
  if (S.user && (!location.hash || ['#/', '#/login', '#/signup'].includes(location.hash))) location.hash = '#/home';
  else route();
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
})();
