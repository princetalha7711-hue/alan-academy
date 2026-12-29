// New-course viewer (Python / Apache Spark) for Alan Academy.
//
// Route (wired by app.js): #/ncourse/<course>/<rest...>
//   rest []                          course home
//   rest ['module', '<1-10>']       module page (topics + projects)
//   rest ['topic', '<m>', '<t>']    topic page
//   rest ['glossary']                glossary with search
//   rest ['placement']               placement test, parts 1-4 in order
//   rest ['quiz', '<bankId>']       quiz, e.g. python:m1:t1:test,
//                                    python:m1:module, python:s1:section
//                                    (bank '<course>:placement' = placement)
//
// ctx = { main, esc, I, sb, user, progress (Map id -> {status, score}),
//         setProgress(id, status, score), toast(msg),
//         token: async () => access token string }
//
// Content (generated separately, served as static files):
//   /content/nc/<course>/index.json, module-<n>.json, glossary.json
//   /img/nc/<course>/<file>.svg   (markdown references images/<file>.svg)
// Quizzes go through POST /api/course; the server shuffles questions and
// options, so the client never reorders anything. A retake is a fresh
// 'start' call. Answer keys never reach this file: correct answers and
// explanations only arrive in the submit response.
//
// Progress keys: nc:<course>:m<m>:t<t> for topics, nc:<bankId> for quizzes
// and placement parts. "Placed out" is derived from consecutive completed
// placement parts and is deliberately shown as different from "completed".

const COURSES = ['python', 'spark'];
const BOX_LABELS = {
  definition: 'Definition', key: 'Key point', formula: 'Formula',
  example: 'Example', warning: 'Warning', realworld: 'Real world',
};

let esc = (s) => String(s ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ---------- small helpers ----------

const route = (course, ...rest) => `#/ncourse/${course}${rest.length ? '/' + rest.join('/') : ''}`;
const quizRoute = (course, bank) => route(course, 'quiz', bank);
const topicKey = (course, m, t) => `nc:${course}:m${m}:t${t}`;

function pRow(ctx, id) {
  const v = ctx.progress && typeof ctx.progress.get === 'function' ? ctx.progress.get(id) : null;
  if (!v) return null;
  return typeof v === 'string' ? { status: v } : v;
}
const pStatus = (ctx, id) => pRow(ctx, id)?.status || null;

// Modules the student placed out of: parts 1..k completed in a row means
// modules 1..k are placed out and study starts at module k + 1.
function placedOutModules(ctx, course) {
  const out = [];
  for (let p = 1; p <= 4; p++) {
    if (pStatus(ctx, `nc:${course}:placement:part${p}`) === 'completed') out.push(p);
    else break;
  }
  return out;
}

const jsonCache = new Map();
function fetchJSON(url) {
  if (!jsonCache.has(url)) {
    jsonCache.set(url, fetch(url).then(async (r) => {
      if (!r.ok) throw new Error(r.status === 404
        ? 'This part of the course has not been published yet.'
        : `Could not load the course content (${r.status}). Check your connection and try again.`);
      return r.json();
    }).catch((e) => { jsonCache.delete(url); throw e; }));
  }
  return jsonCache.get(url);
}
const loadIndex = (course) => fetchJSON(`/content/nc/${course}/index.json`);
const loadModule = (course, n) => fetchJSON(`/content/nc/${course}/module-${n}.json`);
const loadGlossary = (course) => fetchJSON(`/content/nc/${course}/glossary.json`);

async function api(ctx, body) {
  let tok = '';
  try { tok = await ctx.token(); } catch { /* handled below */ }
  if (!tok) throw new Error('You need to be signed in to take a test. Sign in, then try again.');
  let r;
  try {
    r = await fetch('/api/course', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${tok}` },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('Could not reach the test server. Check your connection and try again.');
  }
  let data = null;
  try { data = await r.json(); } catch { /* non-JSON error page */ }
  if (!r.ok) {
    throw new Error((data && (data.error || data.message)) ||
      (r.status === 401 || r.status === 403
        ? 'Your sign-in has expired. Sign in again, then retake the test.'
        : `The test server returned an error (${r.status}). Please try again.`));
  }
  return data;
}

// ---------- markdown (no external deps; HTML is escaped first) ----------

// Diagram paths in content are relative (images/x.svg, or a longer path in
// quiz banks); the published files live flat under /img/nc/<course>/.
function imgSrc(course, src) {
  const s = String(src || '').trim();
  if (/^(https?:|data:|blob:)/i.test(s) || s.startsWith('/img/')) return s;
  const base = s.split('/').pop();
  return `/img/nc/${course}/${base}`;
}

function inline(text, course) {
  // Park code spans behind placeholders first: their contents are shown
  // literally (no formatting, no [S..] stripping inside them), while bold or
  // links wrapping a code span still work across the placeholder.
  const codes = [];
  const parked = String(text ?? '').replace(/(`+)([\s\S]+?)\1/g, (_, _ticks, body) => {
    codes.push(`<code>${esc(body.replace(/^ | $/g, ''))}</code>`);
    return `\u0000${codes.length - 1}\u0000`;
  });
  return inlineText(parked, course)
    .replace(/\u0000(\d+)\u0000/g, (_, n) => codes[Number(n)] ?? '');
}

function inlineText(text, course) {
  // Hide source marks like [S1] from students.
  let s = esc(String(text).replace(/\s*\[S\d+\]/g, ''));
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)[^)]*\)/g,
    (_, alt, src) => `<img class="nc-img" src="${esc(imgSrc(course, src))}" alt="${alt}" loading="lazy" tabindex="0" role="button" aria-label="Zoom diagram: ${alt}">`);
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)[^)]*\)/g, (_, label, href) => {
    const raw = href.replace(/&amp;/g, '&');
    if (!/^(https?:\/\/|mailto:|#|\/(?!\/)|\.\.?\/|[\w-]+\/)/i.test(raw)) return label;
    const ext = /^https?:\/\//i.test(raw);
    return `<a href="${href}"${ext ? ' target="_blank" rel="noopener noreferrer"' : ''}>${label}</a>`;
  });
  // Flanking guards keep arithmetic like 6**3 or 2 * 3 * 4 literal.
  s = s.replace(/(?<![\w*])\*\*(?!\s)(.+?)(?<!\s)\*\*/g, '<strong>$1</strong>')
       .replace(/(?<![\w_])__(?!\s)(.+?)(?<!\s)__(?![\w_])/g, '<strong>$1</strong>')
       .replace(/~~(?!\s)(.+?)(?<!\s)~~/g, '<del>$1</del>')
       .replace(/(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*/g, '<em>$1</em>')
       .replace(/(?<![\w>])_([^_\n]+)_(?![\w])/g, '<em>$1</em>');
  return s;
}

const isBlockStart = (line) =>
  /^\s*(#{1,6}\s|```|~~~|:{3,}\w|>\s?|[-*+]\s|\d+[.)]\s|---+\s*$|\*\*\*+\s*$|___+\s*$)/.test(line);

function splitRow(line) {
  const s = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells = [];
  let cur = '', inCode = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === '\\' && s[i + 1] === '|') { cur += '|'; i++; }
    else if (c === '`') { inCode = !inCode; cur += c; }
    else if (c === '|' && !inCode) { cells.push(cur.trim()); cur = ''; }
    else cur += c;
  }
  cells.push(cur.trim());
  return cells;
}
const isTableSep = (line) => /^\s*\|?[\s:|-]+\|?\s*$/.test(line) && line.includes('-') && line.includes('|');

function parseList(lines, start, course) {
  const first = lines[start].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const startNum = ordered ? parseInt(first[2], 10) : 1;
  const items = [];
  let i = start;
  while (i < lines.length) {
    const line = lines[i];
    const m = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
    if (!line.trim()) { // loose list: keep going if another item follows
      const next = lines.slice(i + 1).find((l) => l.trim());
      if (next && /^(\s*)([-*+]|\d+[.)])\s+/.test(next) &&
          next.match(/^(\s*)/)[1].length >= base && items.length) { i++; continue; }
      break;
    }
    if (m && m[1].length === base && /\d/.test(m[2]) === ordered) {
      items.push({ text: m[3], sub: [] }); i++;
    } else if (m && m[1].length > base && items.length) {
      const [html, next] = parseList(lines, i, course);
      items[items.length - 1].sub.push(html); i = next;
    } else if (items.length && /^\s{2,}\S/.test(line) && !isBlockStart(line.trim())) {
      items[items.length - 1].text += ' ' + line.trim(); i++;
    } else break;
  }
  const tag = ordered ? 'ol' : 'ul';
  const html = `<${tag} class="nc-list"${ordered && startNum !== 1 ? ` start="${startNum}"` : ''}>` +
    items.map((it) => {
      const task = it.text.match(/^\[([ xX])\]\s+(.*)$/);
      const body = task
        ? `<label class="nc-task"><input type="checkbox" disabled${task[1].toLowerCase() === 'x' ? ' checked' : ''}> <span>${inline(task[2], course)}</span></label>`
        : inline(it.text, course);
      return `<li>${body}${it.sub.join('')}</li>`;
    }).join('') + `</${tag}>`;
  return [html, i];
}

function md(text, course) {
  const lines = String(text ?? '').replace(/\r\n?/g, '\n').split('\n');
  return renderBlocks(lines, course);
}

function renderBlocks(lines, course) {
  let html = '', i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fence = line.match(/^\s*(```|~~~)\s*([\w+-]*)\s*$/);
    if (fence) {
      const body = [];
      i++;
      while (i < lines.length && !/^\s*(```|~~~)\s*$/.test(lines[i])) body.push(lines[i++]);
      i++; // closing fence (or EOF)
      html += `<div class="nc-code">${fence[2] ? `<span class="nc-code-lang">${esc(fence[2])}</span>` : ''}` +
        `<pre tabindex="0"><code>${esc(body.join('\n'))}</code></pre></div>`;
      continue;
    }

    const box = line.match(/^\s*:{3,}\s*(\w+)\s*(.*?)\s*$/);
    if (box) {
      const type = box[1].toLowerCase();
      const label = BOX_LABELS[type] || (type.charAt(0).toUpperCase() + type.slice(1));
      const title = box[2] && box[2].toLowerCase() !== label.toLowerCase() ? box[2] : '';
      const body = [];
      let depth = 1;
      i++;
      while (i < lines.length) {
        if (/^\s*:{3,}\s*\w+/.test(lines[i])) depth++;
        else if (/^\s*:{3,}\s*$/.test(lines[i]) && --depth === 0) { i++; break; }
        body.push(lines[i++]);
      }
      html += `<aside class="nc-box nc-box-${esc(type)}"><p class="nc-box-label">${esc(label)}</p>` +
        (title ? `<p class="nc-box-title">${inline(title, course)}</p>` : '') +
        renderBlocks(body, course) + '</aside>';
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (heading) { // demote one level: the page already has its own h1
      const level = Math.min(heading[1].length + 1, 6);
      html += `<h${level}>${inline(heading[2], course)}</h${level}>`;
      i++; continue;
    }

    if (/^\s*(---+|\*\*\*+|___+)\s*$/.test(line)) { html += '<hr class="nc-hr">'; i++; continue; }

    if (line.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const head = splitRow(line);
      const align = splitRow(lines[i + 1]).map((c) =>
        /^:-+:$/.test(c) ? 'center' : /^-+:$/.test(c) ? 'right' : /^:-+$/.test(c) ? 'left' : '');
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) rows.push(splitRow(lines[i++]));
      const cell = (tag, c, j) => `<${tag}${align[j] ? ` style="text-align:${align[j]}"` : ''}>${inline(c ?? '', course)}</${tag}>`;
      html += '<div class="nc-tablewrap" tabindex="0"><table><thead><tr>' +
        head.map((c, j) => cell('th', c, j)).join('') + '</tr></thead><tbody>' +
        rows.map((r) => '<tr>' + head.map((_, j) => cell('td', r[j], j)).join('') + '</tr>').join('') +
        '</tbody></table></div>';
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/, ''));
      html += `<blockquote class="nc-quote">${renderBlocks(body, course)}</blockquote>`;
      continue;
    }

    if (/^(\s*)([-*+]|\d+[.)])\s+/.test(line)) {
      const [listHtml, next] = parseList(lines, i, course);
      html += listHtml; i = next; continue;
    }

    const imgOnly = line.trim().match(/^!\[([^\]]*)\]\(([^)\s]+)[^)]*\)$/);
    if (imgOnly) {
      i++;
      // An italic "Caption: ..." line right after the image is its caption.
      let j = i;
      while (j < lines.length && !lines[j].trim()) j++;
      let caption = '';
      const cap = j < lines.length && lines[j].trim().match(/^\*(Caption:[\s\S]*)\*$/);
      if (cap) { caption = cap[1]; i = j + 1; }
      html += `<figure class="nc-figure"><img class="nc-img" src="${esc(imgSrc(course, imgOnly[2]))}" ` +
        `alt="${esc(imgOnly[1])}" loading="lazy" tabindex="0" role="button" ` +
        `aria-label="Zoom diagram: ${esc(imgOnly[1])}">` +
        (caption ? `<figcaption>${inline(caption, course)}</figcaption>` : '') +
        '<span class="nc-zoom-hint">Tap the diagram to zoom</span></figure>';
      continue;
    }

    const para = [line.trim()];
    i++;
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i]) &&
           !(lines[i].includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1]))) {
      para.push(lines[i].trim()); i++;
    }
    html += `<p>${inline(para.join(' '), course)}</p>`;
  }
  return html;
}

// Markdown-lite for quiz questions/options/explanations: full block rendering
// when the text has structure, plain inline otherwise (no stray <p> in a label).
function mdLite(text, course) {
  const s = String(text ?? '');
  return /(^|\n)\s*(```|~~~|#{1,6}\s|[-*+]\s|\d+[.)]\s|>\s|\|)/.test(s) || s.includes('\n\n')
    ? md(s, course)
    : inline(s.replace(/\s*\n\s*/g, ' '), course);
}

// ---------- diagram zoom overlay ----------

function openZoom(src, alt) {
  document.querySelector('.nc-zoom-overlay')?.remove();
  const prevFocus = document.activeElement;
  const overlay = document.createElement('div');
  overlay.className = 'nc-zoom-overlay';
  overlay.setAttribute('role', 'dialog');
  overlay.setAttribute('aria-modal', 'true');
  overlay.setAttribute('aria-label', alt ? `Diagram: ${alt}` : 'Diagram');
  overlay.innerHTML =
    '<div class="nc-zoom-bar">' +
    '<button type="button" class="btn sm line nc-zoom-toggle" aria-pressed="false">Zoom in</button>' +
    '<button type="button" class="btn sm nc-zoom-close">Close</button></div>' +
    `<div class="nc-zoom-scroll"><img src="${esc(src)}" alt="${esc(alt)}"></div>`;
  document.body.append(overlay);
  const img = overlay.querySelector('img');
  const toggle = overlay.querySelector('.nc-zoom-toggle');
  const close = () => {
    overlay.remove();
    document.removeEventListener('keydown', onKey, true);
    if (prevFocus && prevFocus.isConnected) prevFocus.focus({ preventScroll: true });
  };
  const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); close(); } };
  document.addEventListener('keydown', onKey, true);
  overlay.querySelector('.nc-zoom-close').addEventListener('click', close);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });
  toggle.addEventListener('click', () => {
    const zoomed = img.classList.toggle('nc-zoomed');
    toggle.setAttribute('aria-pressed', String(zoomed));
    toggle.textContent = zoomed ? 'Zoom out' : 'Zoom in';
  });
  img.addEventListener('click', () => toggle.click());
  overlay.querySelector('.nc-zoom-close').focus();
}

// ---------- shared page pieces ----------

function statusPill(ctx, id) {
  const row = pRow(ctx, id);
  if (!row) return '';
  if (row.status === 'completed') {
    return `<span class="pill good">Completed${row.score != null ? ` · ${esc(row.score)}%` : ''}</span>`;
  }
  if (row.status === 'started') return '<span class="pill">In progress</span>';
  return '';
}

function topicRow(ctx, course, m, t, placed) {
  const done = pStatus(ctx, topicKey(course, m, t.n)) === 'completed';
  const isPlaced = !done && placed.includes(m);
  return `<a class="list-row nc-topic-row" href="${route(course, 'topic', m, t.n)}">` +
    `<span class="ix${done ? ' done' : ''}">${done ? ctx.I('check', 16) : t.n}</span>` +
    `<span class="grow t">${esc(t.title)}</span>` +
    (done ? '<span class="pill good">Completed</span>'
      : isPlaced ? '<span class="pill nc-pill-placed">Placed out</span>' : '') +
    `${ctx.I('chevron')}</a>`;
}

function errorView(ctx, mount, course, err, retry) {
  mount.innerHTML = `<div class="card nc-error"><h2 class="h2">This page didn't load</h2>` +
    `<p class="muted">${esc(err?.message || 'Something went wrong. Your progress is safe.')}</p>` +
    `<div class="row"><button type="button" class="btn" data-nc-retry>Try again</button>` +
    `<a class="btn line" href="${route(course)}">Course home</a></div></div>`;
  mount.querySelector('[data-nc-retry]').addEventListener('click', retry);
}

const loading = (mount, label) => {
  mount.innerHTML = `<div class="skeleton" style="height:120px;margin-bottom:20px" aria-hidden="true"></div>` +
    `<p class="muted" role="status">${esc(label)}</p><div class="skeleton" style="height:320px" aria-hidden="true"></div>`;
};

// ---------- course home ----------

async function viewHome(ctx, course, mount) {
  loading(mount, 'Loading the course…');
  const idx = await loadIndex(course);
  if (!mount.isConnected) return;
  document.title = `${idx.title} · Cormandria`;
  const placed = placedOutModules(ctx, course);
  const modules = (idx.sections || []).flatMap((s) => s.modules || []);
  const allTopics = modules.flatMap((m) => (m.topics || []).map((t) => [m.n, t.n]));
  const doneCount = allTopics.filter(([m, t]) => pStatus(ctx, topicKey(course, m, t)) === 'completed').length;
  const pct = allTopics.length ? Math.round((doneCount / allTopics.length) * 100) : 0;

  const moduleHtml = (m) => {
    const topics = m.topics || [];
    const done = topics.filter((t) => pStatus(ctx, topicKey(course, m.n, t.n)) === 'completed').length;
    return `<div class="nc-module"><div class="row between nc-module-head">` +
      `<h3 class="h3"><a href="${route(course, 'module', m.n)}">Module ${esc(m.n)}: ${esc(m.title)}</a></h3>` +
      (placed.includes(m.n) && done < topics.length ? '<span class="pill nc-pill-placed">Placed out</span>' : '') +
      `<span class="muted small">${done} of ${topics.length} topics completed</span></div>` +
      `<div class="bar good"><i style="width:${topics.length ? Math.round((done / topics.length) * 100) : 0}%"></i></div>` +
      topics.map((t) => topicRow(ctx, course, m.n, t, placed)).join('') +
      `<div class="row nc-actions"><a class="btn sm line" href="${quizRoute(course, `${course}:m${m.n}:module`)}">Module ${esc(m.n)} test</a>` +
      `${statusPill(ctx, `nc:${course}:m${m.n}:module`)}` +
      `<a class="btn sm ghost" href="${route(course, 'module', m.n)}" data-nc-projects>Projects</a></div></div>`;
  };

  mount.innerHTML =
    `<p class="eyebrow">New course</p><h1 class="h1">${esc(idx.title)}</h1>` +
    (idx.blurb ? `<p class="lede">${esc(idx.blurb)}</p>` : '') +
    `<div class="nc-note" role="note"><strong>Honest status:</strong> this is a new course. ` +
    `It has not yet had its final owner review or a pilot run with real students, so some ` +
    `wording and questions may still change. It makes no promise of a job or a certificate; ` +
    `what it offers is the material, practice, tests and projects below.</div>` +
    `<div class="row nc-actions"><a class="btn" href="${route(course, 'placement')}">Take the placement test</a>` +
    `<a class="btn line" href="${route(course, 'glossary')}">Glossary</a></div>` +
    (placed.length
      ? `<p class="nc-placed-note">Your placement test placed you out of module${placed.length > 1 ? 's' : ''} ` +
        `${placed.join(', ')}, so the suggested start is <a href="${route(course, 'module', placed.length + 1)}">module ${placed.length + 1}</a>. ` +
        `Placed out is not the same as completed: those topics are not marked done, and you can still study them.</p>`
      : `<p class="muted small">Not sure where to start? The placement test checks modules 1–4, one part at a time, and suggests a starting module.</p>`) +
    `<div class="card nc-progress-card"><div class="row between"><span class="eyebrow">Your progress</span>` +
    `<span class="muted small">${doneCount} of ${allTopics.length} topics completed</span></div>` +
    `<div class="bar good"><i style="width:${pct}%"></i></div></div>` +
    (idx.overview_md ? `<div class="nc-prose">${md(idx.overview_md, course)}</div>` : '') +
    (idx.sections || []).map((s) =>
      `<section class="card nc-section"><p class="eyebrow">Section ${esc(s.n)}</p>` +
      `<h2 class="h2">${esc(s.title)}</h2>` +
      (s.modules || []).map(moduleHtml).join('') +
      `<div class="row nc-actions"><a class="btn sm line" href="${quizRoute(course, `${course}:s${s.n}:section`)}">Section ${esc(s.n)} test</a>` +
      `${statusPill(ctx, `nc:${course}:s${s.n}:section`)}</div>` +
      (s.papers_md
        ? `<details class="nc-papers"><summary>Section ${esc(s.n)} papers and further reading</summary>` +
          `<div class="nc-prose">${md(s.papers_md, course)}</div></details>`
        : '') +
      '</section>').join('');

  mount.querySelectorAll('[data-nc-projects]').forEach((a) =>
    a.addEventListener('click', () => { try { sessionStorage.setItem('nc-scroll', 'projects'); } catch { /* private mode */ } }));
}

// ---------- module page ----------

async function viewModule(ctx, course, mount, n) {
  loading(mount, 'Loading the module…');
  const [idx, mod] = await Promise.all([loadIndex(course), loadModule(course, n)]);
  if (!mount.isConnected) return;
  const fromIndex = (idx.sections || []).flatMap((s) => s.modules || []).find((m) => m.n === n) || {};
  const title = mod.title || fromIndex.title || `Module ${n}`;
  const topics = (mod.topics && mod.topics.length ? mod.topics : fromIndex.topics) || [];
  const projects = mod.projects_md || fromIndex.projects_md || '';
  const placed = placedOutModules(ctx, course);
  document.title = `Module ${n}: ${title} · Cormandria`;

  mount.innerHTML =
    `<p class="eyebrow"><a href="${route(course)}">${esc(idx.title)}</a></p>` +
    `<h1 class="h1">Module ${esc(n)}: ${esc(title)}</h1>` +
    (placed.includes(n)
      ? '<p class="nc-placed-note">Your placement test placed you out of this module. That is not the same as completing it: the topics below are not marked done, and studying them is still open to you.</p>'
      : '') +
    `<div class="row nc-actions"><a class="btn" href="${quizRoute(course, `${course}:m${n}:module`)}">Module ${esc(n)} test</a>` +
    `${statusPill(ctx, `nc:${course}:m${n}:module`)}` +
    `<a class="btn line" href="${route(course, 'glossary')}">Glossary</a>` +
    `<a class="btn ghost" href="${route(course)}">Course home</a></div>` +
    `<section class="card nc-section"><h2 class="h2">Topics</h2>` +
    topics.map((t) => topicRow(ctx, course, n, t, placed)).join('') + '</section>' +
    (projects
      ? `<section class="card nc-section" id="nc-projects"><h2 class="h2">Projects</h2>` +
        `<div class="nc-prose">${md(projects, course)}</div></section>`
      : '');

  let scrollTo = null;
  try { scrollTo = sessionStorage.getItem('nc-scroll'); sessionStorage.removeItem('nc-scroll'); } catch { /* ignore */ }
  if (scrollTo === 'projects') mount.querySelector('#nc-projects')?.scrollIntoView();
}

// ---------- topic page ----------

async function viewTopic(ctx, course, mount, m, t) {
  loading(mount, 'Loading the topic…');
  const [idx, mod] = await Promise.all([loadIndex(course), loadModule(course, m)]);
  if (!mount.isConnected) return;
  const topic = (mod.topics || []).find((x) => x.n === t);
  if (!topic) throw new Error(`Topic ${t} of module ${m} was not found in this course.`);
  const flat = (idx.sections || []).flatMap((s) => (s.modules || []).flatMap((mm) =>
    (mm.topics || []).map((tt) => ({ m: mm.n, t: tt.n, title: tt.title }))));
  const pos = flat.findIndex((x) => x.m === m && x.t === t);
  const prev = pos > 0 ? flat[pos - 1] : null;
  const next = pos >= 0 && pos < flat.length - 1 ? flat[pos + 1] : null;
  const key = topicKey(course, m, t);
  const done = pStatus(ctx, key) === 'completed';
  document.title = `${topic.title} · Cormandria`;

  const actions = () =>
    `<div class="row nc-actions">` +
    `<a class="btn sm line" href="${quizRoute(course, `${course}:m${m}:t${t}:test`)}">Topic test</a>` +
    `${statusPill(ctx, `nc:${course}:m${m}:t${t}:test`)}` +
    `<a class="btn sm line" href="${quizRoute(course, `${course}:m${m}:t${t}:review`)}">Topic review</a>` +
    `${statusPill(ctx, `nc:${course}:m${m}:t${t}:review`)}` +
    `<a class="btn sm ghost" href="${route(course, 'glossary')}">Glossary</a></div>`;

  mount.innerHTML =
    `<p class="eyebrow"><a href="${route(course)}">${esc(idx.title)}</a> · ` +
    `<a href="${route(course, 'module', m)}">Module ${esc(m)}</a> · Topic ${esc(t)}</p>` +
    `<h1 class="h1">${esc(topic.title)}</h1>` + actions() +
    `<article class="nc-prose">${md(topic.md || '', course)}</article>` +
    `<div class="card nc-complete-card"><div class="row between">` +
    `<span>${done ? 'You have marked this topic complete.' : 'Finished reading? Mark it complete to track your progress.'}</span>` +
    `<button type="button" class="btn" data-nc-complete${done ? ' disabled' : ''}>` +
    `${done ? `${ctx.I('check', 16)} Completed` : 'Mark complete'}</button></div></div>` +
    actions() +
    `<nav class="nc-pager" aria-label="Topic navigation">` +
    (prev ? `<a class="btn line" href="${route(course, 'topic', prev.m, prev.t)}">${ctx.I('arrowLeft', 16)} Module ${esc(prev.m)}, topic ${esc(prev.t)}: ${esc(prev.title)}</a>` : '<span></span>') +
    (next ? `<a class="btn" href="${route(course, 'topic', next.m, next.t)}">Module ${esc(next.m)}, topic ${esc(next.t)}: ${esc(next.title)} ${ctx.I('arrow', 16)}</a>`
          : `<a class="btn" href="${route(course, 'module', m)}">Back to module ${esc(m)}</a>`) +
    '</nav>';

  const btn = mount.querySelector('[data-nc-complete]');
  if (btn && !done) btn.addEventListener('click', async () => {
    btn.disabled = true;
    btn.textContent = 'Saving…';
    const ok = await ctx.setProgress(key, 'completed');
    if (!mount.isConnected) return;
    if (ok === false) {
      btn.disabled = false;
      btn.textContent = 'Mark complete';
      ctx.toast('Could not save. Check your connection and try again.');
    } else {
      btn.innerHTML = `${ctx.I('check', 16)} Completed`;
      ctx.toast('Topic marked complete.');
    }
  });
}

// ---------- glossary ----------

async function viewGlossary(ctx, course, mount) {
  loading(mount, 'Loading the glossary…');
  const [idx, terms] = await Promise.all([loadIndex(course), loadGlossary(course)]);
  if (!mount.isConnected) return;
  const list = Array.isArray(terms) ? terms : (terms.terms || []);
  document.title = `Glossary · ${idx.title} · Cormandria`;

  mount.innerHTML =
    `<p class="eyebrow"><a href="${route(course)}">${esc(idx.title)}</a></p>` +
    '<h1 class="h1">Glossary</h1>' +
    '<p class="muted">Every term the course defines, in one place. Search by word or by meaning.</p>' +
    '<label class="nc-search-label" for="nc-glossary-search">Search the glossary</label>' +
    '<input id="nc-glossary-search" type="search" placeholder="e.g. partition" autocomplete="off">' +
    '<p class="muted small" data-nc-count role="status"></p>' +
    '<div class="card nc-glossary" data-nc-list></div>' +
    `<div class="row nc-actions"><a class="btn line" href="${route(course)}">Course home</a></div>`;

  const input = mount.querySelector('#nc-glossary-search');
  const listEl = mount.querySelector('[data-nc-list]');
  const countEl = mount.querySelector('[data-nc-count]');
  const render = () => {
    const q = input.value.trim().toLowerCase();
    const hits = q
      ? list.filter((x) => `${x.term} ${x.def}`.toLowerCase().includes(q))
      : list;
    countEl.textContent = q ? `${hits.length} of ${list.length} terms match.` : `${list.length} terms.`;
    listEl.innerHTML = hits.length
      ? hits.map((x) => `<div class="nc-term"><h2 class="nc-term-name">${esc(x.term)}</h2>` +
          `<div class="nc-term-def">${mdLite(x.def, course)}</div></div>`).join('')
      : '<p class="muted">No term matches that search. Try a shorter word.</p>';
  };
  input.addEventListener('input', render);
  render();
}

// ---------- quizzes ----------

function bankTitle(course, bank) {
  const parts = String(bank).split(':');
  const m = parts.find((p) => /^m\d+$/.test(p));
  const t = parts.find((p) => /^t\d+$/.test(p));
  const s = parts.find((p) => /^s\d+$/.test(p));
  if (parts.includes('placement')) return 'Placement test';
  if (m && t) return `Module ${m.slice(1)}, topic ${t.slice(1)} ${parts.includes('review') ? 'review' : 'test'}`;
  if (m) return `Module ${m.slice(1)} test`;
  if (s) return `Section ${s.slice(1)} test`;
  return 'Test';
}

// Runs one sitting in `mount`. opts: { passPct (override), heading,
// onDone(result) -> extra HTML for the result screen, retakeLabel|null }.
async function runQuiz(ctx, course, bank, mount, opts = {}) {
  mount.innerHTML = '<p class="muted" role="status">Preparing your questions…</p>' +
    '<div class="skeleton" style="height:300px" aria-hidden="true"></div>';
  let data;
  try {
    data = await api(ctx, { action: 'start', bank });
  } catch (err) {
    if (!mount.isConnected) return;
    mount.innerHTML = `<div class="card nc-error"><h2 class="h2">The test didn't start</h2>` +
      `<p class="muted">${esc(err.message)}</p>` +
      '<button type="button" class="btn" data-nc-retry>Try again</button></div>';
    mount.querySelector('[data-nc-retry]').addEventListener('click',
      () => runQuiz(ctx, course, bank, mount, opts));
    return;
  }
  if (!mount.isConnected) return;
  const questions = data.questions || [];
  const passPct = opts.passPct ?? data.pass_pct ?? 80;
  const title = opts.heading || data.title || bankTitle(course, bank);

  mount.innerHTML =
    `<h2 class="h2">${esc(title)}</h2>` +
    `<p class="muted small">${questions.length} questions · pass mark ${esc(passPct)}% · ` +
    'questions and options are shuffled each sitting.</p>' +
    '<form class="nc-quiz" novalidate>' +
    questions.map((q, qi) => {
      const options = (q.options || []).map((o) => (typeof o === 'string' ? o : (o?.text ?? String(o))));
      return `<fieldset class="card nc-question" data-q="${qi}">` +
        `<legend class="nc-qnum">Question ${qi + 1} of ${questions.length}</legend>` +
        `<div class="nc-qtext">${mdLite(q.question ?? q.text ?? '', course)}</div>` +
        (q.image ? `<figure class="nc-figure"><img class="nc-img" src="${esc(imgSrc(course, q.image))}" ` +
          'alt="Diagram for this question" loading="lazy" tabindex="0" role="button" ' +
          'aria-label="Zoom diagram for this question">' +
          '<span class="nc-zoom-hint">Tap the diagram to zoom</span></figure>' : '') +
        options.map((o, oi) =>
          `<label class="nc-option"><input type="radio" name="nc-q-${qi}" value="${esc(o)}">` +
          `<span class="nc-option-text">${mdLite(o, course)}</span></label>`).join('') +
        '</fieldset>';
    }).join('') +
    '<p class="err" data-nc-err role="alert"></p>' +
    '<div class="row nc-actions"><button type="submit" class="btn">Submit answers</button></div></form>';

  const form = mount.querySelector('form');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const answers = {};
    const unanswered = [];
    questions.forEach((q, qi) => {
      const picked = form.querySelector(`input[name="nc-q-${qi}"]:checked`);
      if (picked) answers[q.id] = picked.value;
      else unanswered.push(qi);
    });
    const errEl = form.querySelector('[data-nc-err]');
    form.querySelectorAll('.nc-question').forEach((el, qi) =>
      el.classList.toggle('nc-unanswered', unanswered.includes(qi)));
    if (unanswered.length) {
      errEl.textContent = `Please answer every question first — ${unanswered.length} ` +
        `${unanswered.length === 1 ? 'is' : 'are'} still blank (question${unanswered.length === 1 ? '' : 's'} ` +
        `${unanswered.map((x) => x + 1).join(', ')}).`;
      form.querySelector(`[data-q="${unanswered[0]}"]`).scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }
    errEl.textContent = '';
    const submitBtn = form.querySelector('[type="submit"]');
    submitBtn.disabled = true;
    submitBtn.textContent = 'Marking…';
    let result;
    try {
      result = await api(ctx, { action: 'submit', sitting: data.sitting, answers });
    } catch (err) {
      if (!mount.isConnected) return;
      submitBtn.disabled = false;
      submitBtn.textContent = 'Submit answers';
      errEl.textContent = `${err.message} Your answers are still here — submit again when you are ready.`;
      return;
    }
    if (!mount.isConnected) return;
    const pct = result.pct ?? (result.total ? Math.round((result.score / result.total) * 100) : 0);
    const passed = opts.passPct != null ? pct >= opts.passPct
      : (typeof result.passed === 'boolean' ? result.passed : pct >= passPct);
    const saved = await ctx.setProgress(`nc:${bank}`, passed ? 'completed' : 'started', pct);
    if (!mount.isConnected) return;
    if (saved === false) ctx.toast('Your result could not be saved. Check your connection.');
    renderResult(ctx, course, bank, mount, {
      title, questions, answers, result, pct, passed, passPct, opts,
    });
    mount.scrollIntoView({ block: 'start' });
  });
}

function renderResult(ctx, course, bank, mount, r) {
  const byId = new Map((r.result.results || []).map((x) => [String(x.id), x]));
  const whyWrong = (v) => {
    if (!v) return '';
    const text = Array.isArray(v) ? v.join('\n\n')
      : typeof v === 'object' ? Object.values(v).join('\n\n') : String(v);
    return text.trim()
      ? `<div class="nc-why"><p class="nc-box-label">Why the other options are wrong</p>${mdLite(text, course)}</div>`
      : '';
  };
  mount.innerHTML =
    `<div class="card nc-result ${r.passed ? 'nc-pass' : 'nc-fail'}">` +
    `<p class="eyebrow">${esc(r.title)}</p>` +
    `<p class="nc-score">${esc(r.result.score)} of ${esc(r.result.total)} · ${esc(r.pct)}%</p>` +
    `<p>${r.passed
      ? `Passed — the pass mark is ${esc(r.passPct)}%. This is recorded as completed.`
      : `Not yet — the pass mark is ${esc(r.passPct)}%. Read the explanations below, then retake when you are ready; a retake reshuffles the questions.`}</p>` +
    '<div class="row nc-actions">' +
    (r.opts.retakeLabel === null ? '' : `<button type="button" class="btn" data-nc-retake>${esc(r.opts.retakeLabel || 'Retake test')}</button>`) +
    (r.opts.onDone ? r.opts.onDone({ pct: r.pct, passed: r.passed, score: r.result.score, total: r.result.total }) : '') +
    '</div></div>' +
    '<h3 class="h3 nc-review-head">Review your answers</h3>' +
    r.questions.map((q, qi) => {
      const res = byId.get(String(q.id)) || {};
      const yours = r.answers[q.id];
      return `<div class="card nc-review ${res.correct ? 'nc-right' : 'nc-wrong'}">` +
        `<p class="nc-qnum">Question ${qi + 1} · <strong>${res.correct ? 'Correct' : 'Not correct'}</strong></p>` +
        `<div class="nc-qtext">${mdLite(q.question ?? q.text ?? '', course)}</div>` +
        (q.image ? `<figure class="nc-figure"><img class="nc-img" src="${esc(imgSrc(course, q.image))}" alt="Diagram for this question" loading="lazy" tabindex="0" role="button" aria-label="Zoom diagram for this question"></figure>` : '') +
        `<p class="nc-your">Your answer: ${mdLite(yours ?? '(no answer)', course)}</p>` +
        (res.correct ? '' : `<p class="nc-correct-answer">Correct answer: ${mdLite(res.correct_answer ?? '', course)}</p>`) +
        (res.explanation ? `<div class="nc-explain">${mdLite(res.explanation, course)}</div>` : '') +
        whyWrong(res.why_others_are_wrong) +
        '</div>';
    }).join('') +
    (r.opts.onDone
      ? `<div class="row nc-actions">${r.opts.onDone({ pct: r.pct, passed: r.passed, score: r.result.score, total: r.result.total })}</div>`
      : '');

  mount.querySelector('[data-nc-retake]')?.addEventListener('click',
    () => runQuiz(ctx, course, bank, mount, r.opts));
  if (r.opts.wireDone) r.opts.wireDone(mount, { pct: r.pct, passed: r.passed });
}

async function viewQuiz(ctx, course, mount, bank) {
  if (bank === `${course}:placement`) return viewPlacement(ctx, course, mount);
  const idx = await loadIndex(course).catch(() => null);
  if (!mount.isConnected) return;
  document.title = `${bankTitle(course, bank)} · Cormandria`;
  mount.innerHTML =
    `<p class="eyebrow"><a href="${route(course)}">${esc(idx?.title || 'Course home')}</a></p>` +
    '<div data-nc-quiz></div>' +
    `<div class="row nc-actions"><a class="btn line" href="${route(course)}">Course home</a>` +
    `<a class="btn ghost" href="${route(course, 'glossary')}">Glossary</a></div>`;
  await runQuiz(ctx, course, bank, mount.querySelector('[data-nc-quiz]'));
}

// ---------- placement ----------

async function viewPlacement(ctx, course, mount) {
  const idx = await loadIndex(course).catch(() => null);
  if (!mount.isConnected) return;
  const courseName = idx?.title || (course === 'spark' ? 'Apache Spark' : 'Python');
  document.title = `Placement test · ${courseName} · Cormandria`;
  const placed = placedOutModules(ctx, course);

  mount.innerHTML =
    `<p class="eyebrow"><a href="${route(course)}">${esc(courseName)}</a></p>` +
    '<h1 class="h1">Placement test</h1>' +
    '<div class="card nc-section"><p>This test checks whether you already know the first four ' +
    'modules. It has four parts, taken one at a time: part 1 covers module 1, part 2 covers ' +
    'module 2, and so on.</p>' +
    '<p>Score <strong>80% or more</strong> on a part and you move to the next part. The first part ' +
    'you do not pass is where you should start studying. Pass all four and the suggested start ' +
    'is module 5.</p>' +
    '<p>Modules you place out of are <strong>not</strong> marked as completed — placement only ' +
    'suggests a starting point, and you can study any module either way. Answer honestly and ' +
    'without help; guessing your way past a module only makes the next one harder.</p>' +
    (placed.length
      ? `<p class="nc-placed-note">Your last placement placed you out of module${placed.length > 1 ? 's' : ''} ` +
        `${placed.join(', ')} (suggested start: module ${placed.length + 1}). Taking it again replaces that result.</p>`
      : '') +
    '<div class="row nc-actions"><button type="button" class="btn" data-nc-start-placement>Start part 1 (module 1)</button>' +
    `<a class="btn line" href="${route(course)}">Course home</a></div></div>` +
    '<div data-nc-placement></div>';

  const stage = mount.querySelector('[data-nc-placement]');
  mount.querySelector('[data-nc-start-placement]').addEventListener('click', (e) => {
    e.currentTarget.closest('.card').remove();
    runPlacementPart(ctx, course, stage, 1, []);
  });
}

function runPlacementPart(ctx, course, stage, part, scores) {
  stage.innerHTML =
    '<div class="row nc-placement-steps" aria-label="Placement progress">' +
    [1, 2, 3, 4].map((p) => {
      const state = p < part ? 'done' : p === part ? 'on' : '';
      const label = p < part ? `Part ${p} passed (${scores[p - 1]}%)`
        : p === part ? `Part ${p} of 4` : `Part ${p}`;
      return `<span class="pill ${state === 'done' ? 'good' : state === 'on' ? 'accent' : ''}">${esc(label)}</span>`;
    }).join('') + '</div><div data-nc-part></div>';

  const bank = `${course}:placement:part${part}`;
  runQuiz(ctx, course, bank, stage.querySelector('[data-nc-part]'), {
    passPct: 80,
    heading: `Placement part ${part} of 4 — module ${part}`,
    retakeLabel: null,
    onDone: ({ pct, passed }) => {
      if (passed && part < 4) {
        return `<button type="button" class="btn" data-nc-next-part>Continue to part ${part + 1} (module ${part + 1})</button>`;
      }
      return '<button type="button" class="btn" data-nc-placement-result>See your placement</button>';
    },
    wireDone: (mountEl, { pct, passed }) => {
      const nextScores = [...scores, pct];
      mountEl.querySelectorAll('[data-nc-next-part]').forEach((b) =>
        b.addEventListener('click', () => {
          runPlacementPart(ctx, course, stage, part + 1, nextScores);
          stage.scrollIntoView({ block: 'start' });
        }));
      mountEl.querySelectorAll('[data-nc-placement-result]').forEach((b) =>
        b.addEventListener('click', () => {
          renderPlacementResult(ctx, course, stage, nextScores, passed);
          stage.scrollIntoView({ block: 'start' });
        }));
    },
  });
}

function renderPlacementResult(ctx, course, stage, scores, lastPassed) {
  // Parts cover modules 1-4; stop at the first part not passed and start
  // at that module. Passing all four means starting at module 5.
  const startModule = lastPassed && scores.length === 4 ? 5 : scores.length;
  const placedOut = scores.map((_, i) => i + 1).filter((m) => m < startModule);
  stage.innerHTML =
    '<div class="card nc-result nc-pass"><p class="eyebrow">Placement result</p>' +
    `<p class="nc-score">Start at module ${startModule}</p>` +
    '<div class="nc-tablewrap" tabindex="0"><table><thead><tr><th>Part</th><th>Covers</th><th>Your score</th><th>Result</th></tr></thead><tbody>' +
    scores.map((pct, i) =>
      `<tr><td>Part ${i + 1}</td><td>Module ${i + 1}</td><td>${esc(pct)}%</td>` +
      `<td>${pct >= 80 ? 'Passed — placed out' : 'Not passed — start here'}</td></tr>`).join('') +
    '</tbody></table></div>' +
    (placedOut.length
      ? `<p>You placed out of module${placedOut.length > 1 ? 's' : ''} ${placedOut.join(', ')}. ` +
        'Placed out is shown separately from completed on the course home page, and those topics ' +
        'are not marked done. If module ' + startModule + ' feels shaky, going back over them is ' +
        'still a good idea.</p>'
      : '<p>That is the normal starting point — the course is written to be followed from module 1.</p>') +
    `<div class="row nc-actions"><a class="btn" href="${route(course, 'module', startModule)}">Go to module ${startModule}</a>` +
    `<a class="btn line" href="${route(course)}">Course home</a>` +
    `<a class="btn ghost" href="${route(course, 'placement')}">Retake placement</a></div></div>`;
}

// ---------- entry point ----------

export async function viewNCourse(ctx, courseId, rest = []) {
  if (typeof ctx.esc === 'function') esc = ctx.esc;
  const course = String(courseId || '').toLowerCase();
  const mount = document.createElement('div');
  mount.className = 'nc';
  ctx.main.innerHTML = '';
  ctx.main.append(mount);

  // Diagram tap-to-zoom, delegated so re-rendered quiz/topic content works.
  mount.addEventListener('click', (e) => {
    const img = e.target.closest('img.nc-img');
    if (img) openZoom(img.currentSrc || img.src, img.alt);
  });
  mount.addEventListener('keydown', (e) => {
    const img = e.target.closest?.('img.nc-img');
    if (img && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      openZoom(img.currentSrc || img.src, img.alt);
    }
  });

  if (!COURSES.includes(course)) {
    mount.innerHTML = '<div class="empty"><h1 class="h1">Course not found</h1>' +
      '<p class="muted">This course does not exist.</p><a class="btn" href="#/courses">All courses</a></div>';
    return;
  }

  const parts = (Array.isArray(rest) ? rest : [rest]).map((x) => String(x));
  const retry = () => viewNCourse(ctx, course, parts);
  try {
    if (parts.length === 0) await viewHome(ctx, course, mount);
    else if (parts[0] === 'module' && /^\d+$/.test(parts[1] || '')) {
      await viewModule(ctx, course, mount, parseInt(parts[1], 10));
    } else if (parts[0] === 'topic' && /^\d+$/.test(parts[1] || '') && /^\d+$/.test(parts[2] || '')) {
      await viewTopic(ctx, course, mount, parseInt(parts[1], 10), parseInt(parts[2], 10));
    } else if (parts[0] === 'glossary') await viewGlossary(ctx, course, mount);
    else if (parts[0] === 'placement') await viewPlacement(ctx, course, mount);
    else if (parts[0] === 'quiz' && parts[1]) await viewQuiz(ctx, course, mount, parts.slice(1).join('/'));
    else {
      mount.innerHTML = '<div class="empty"><h1 class="h1">Page not found</h1>' +
        `<p class="muted">That page is not part of this course.</p>` +
        `<a class="btn" href="${route(course)}">Course home</a></div>`;
    }
  } catch (err) {
    if (mount.isConnected) errorView(ctx, mount, course, err, retry);
  }
}
