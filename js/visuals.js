// Interactive concept visuals, one per lesson. mountVisual(el, id) fills el.
// Plain canvas/SVG, no libraries. Every visual reacts to the student's input.
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
// Visuals sit in a dark 'tech' panel: ink-blue, amber and ivory on night.
const C = () => ({ a: '#2DD4BF', b: '#F2B23D', c: '#ECF2FA', w: '#FFC46B', bad: '#FF7A6B', text: '#ECF2FA', muted: '#9DB0C9', line: '#1F3A63', bg: '#0A1A33' });
const rng = (s) => () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const h = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };

function canvas(el, w = 640, ht = 360) {
  const cv = document.createElement('canvas'); const r = Math.min(devicePixelRatio || 1, 2);
  cv.width = w * r; cv.height = ht * r; cv.setAttribute('role', 'img');
  const x = cv.getContext('2d'); x.scale(r, r); el.append(cv);
  return { cv, x, w, h: ht };
}
function controls(el, html) { const d = h(`<div class="controls">${html}</div>`); el.append(d); return (s) => d.querySelector(s); }
const say = (el, text) => { let p = el.querySelector('.vsay'); if (!p) { p = h('<p class="small muted vsay" aria-live="polite" style="margin:10px 0 0"></p>'); el.append(p); } p.textContent = text; };

// ---- shared 2D dataset + tiny decision tree (used by tree & forest) ----
function moons(n, noise, seed) {
  const r = rng(seed), pts = [];
  for (let i = 0; i < n; i++) {
    const cls = i % 2, t = Math.PI * r();
    const x = cls ? 1 - Math.cos(t) : Math.cos(t), y = cls ? 0.5 - Math.sin(t) : Math.sin(t);
    pts.push({ x: (x + 1.2) / 3.4 + (r() - 0.5) * noise, y: 1 - ((y + 0.8) / 2.2 + (r() - 0.5) * noise), c: cls });
  }
  return pts;
}
const gini = (p) => { if (!p.length) return 0; const k = p.filter((q) => q.c).length / p.length; return 1 - k * k - (1 - k) * (1 - k); };
function grow(p, depth, r, randFeat) {
  const k = p.filter((q) => q.c).length / (p.length || 1);
  if (depth === 0 || p.length < 2 || k === 0 || k === 1) return { leaf: k };
  let best = null;
  const feats = randFeat ? [r() < 0.5 ? 'x' : 'y'] : ['x', 'y'];
  for (const f of feats) for (const q of p) {
    const L = p.filter((z) => z[f] <= q[f]), R = p.filter((z) => z[f] > q[f]);
    if (!L.length || !R.length) continue;
    const s = (L.length * gini(L) + R.length * gini(R)) / p.length;
    if (!best || s < best.s) best = { s, f, t: q[f], L, R };
  }
  if (!best) return { leaf: k };
  return { f: best.f, t: best.t, l: grow(best.L, depth - 1, r, randFeat), r: grow(best.R, depth - 1, r, randFeat) };
}
const pred = (n, q) => (n.leaf !== undefined ? n.leaf : pred(q[n.f] <= n.t ? n.l : n.r, q));
function paintRegions(x, w, ht, f) {
  const s = 8;
  for (let i = 0; i < w; i += s) for (let j = 0; j < ht; j += s) {
    const v = f({ x: (i + s / 2) / w, y: (j + s / 2) / ht });
    x.fillStyle = `rgba(${Math.round(45 + (242 - 45) * v)},${Math.round(212 + (178 - 212) * v)},${Math.round(191 + (61 - 191) * v)},0.28)`;
    x.fillRect(i, j, s, s);
  }
}
function dots(x, w, ht, pts) {
  for (const p of pts) { x.beginPath(); x.arc(p.x * w, p.y * ht, 4.5, 0, 7); x.fillStyle = p.c ? '#F2B23D' : '#2DD4BF'; x.fill(); x.strokeStyle = '#0A1A33'; x.lineWidth = 1.2; x.stroke(); }
}

const V = {
  aimap(el) {
    const info = { AI: 'Artificial Intelligence — any system doing tasks we call intelligent: search, planning, rules, learning. e.g. route planners, chess engines, expert systems.', ML: 'Machine Learning — AI that learns patterns from data. e.g. spam filters, credit scoring, random forests.', DL: 'Deep Learning — ML with many-layered neural networks. e.g. image recognition, speech, ChatGPT-style LLMs.' };
    const svg = h(`<svg viewBox="0 0 640 340" aria-label="Nested circles: AI contains ML contains DL">
      <circle data-k="AI" cx="320" cy="175" r="160" fill="rgba(45,212,191,.18)" stroke="#2DD4BF" stroke-width="2" style="cursor:pointer"/>
      <circle data-k="ML" cx="320" cy="205" r="110" fill="rgba(242,178,61,.18)" stroke="#F2B23D" stroke-width="2" style="cursor:pointer"/>
      <circle data-k="DL" cx="320" cy="235" r="62" fill="rgba(236,242,250,.25)" stroke="#ECF2FA" stroke-width="2" style="cursor:pointer"/>
      <text x="320" y="48" text-anchor="middle" fill="currentColor" font-size="22" font-weight="700" pointer-events="none">AI</text>
      <text x="320" y="128" text-anchor="middle" fill="currentColor" font-size="20" font-weight="700" pointer-events="none">Machine Learning</text>
      <text x="320" y="242" text-anchor="middle" fill="currentColor" font-size="18" font-weight="700" pointer-events="none">Deep Learning</text></svg>`);
    svg.style.color = C().text; el.append(svg);
    svg.querySelectorAll('circle').forEach((c) => c.addEventListener('click', (e) => { e.stopPropagation(); say(el, info[c.dataset.k]); }));
    say(el, 'Tap a circle to see what belongs in it.');
  },

  search(el) {
    const W = 20, H = 11, S = 30, { x, w, h: ht } = canvas(el, W * S, H * S);
    const walls = new Set(); const r = rng(7);
    for (let i = 0; i < 55; i++) walls.add(`${Math.floor(r() * W)},${Math.floor(r() * H)}`);
    for (let j = 1; j < 9; j++) walls.add(`10,${j}`);
    const start = [1, 5], goal = [18, 5]; walls.delete('1,5'); walls.delete('18,5');
    const draw = (seen = new Set(), path = []) => {
      x.clearRect(0, 0, w, ht);
      for (let i = 0; i < W; i++) for (let j = 0; j < H; j++) {
        const k = `${i},${j}`;
        x.fillStyle = walls.has(k) ? '#1F3A63' : path.includes(k) ? '#FFC46B' : seen.has(k) ? 'rgba(45,212,191,.45)' : 'rgba(255,255,255,.03)';
        x.fillRect(i * S + 1, j * S + 1, S - 2, S - 2);
      }
      x.fillStyle = '#F2B23D'; x.fillRect(start[0] * S + 4, start[1] * S + 4, S - 8, S - 8);
      x.fillStyle = '#ECF2FA'; x.fillRect(goal[0] * S + 4, goal[1] * S + 4, S - 8, S - 8);
    };
    let timer;
    const run = (astar) => {
      clearInterval(timer);
      const hfn = (p) => (astar ? Math.abs(p[0] - goal[0]) + Math.abs(p[1] - goal[1]) : 0);
      const open = [[start, 0]], g = { [start]: 0 }, prev = {}, seen = new Set();
      timer = setInterval(() => {
        for (let step = 0; step < 3 && open.length; step++) {
          open.sort((a, b) => a[1] - b[1]); const [p] = open.shift(); const k = `${p}`;
          if (seen.has(k)) continue; seen.add(k);
          if (k === `${goal}`) { clearInterval(timer); const path = []; let c = k; while (c) { path.push(c); c = prev[c]; } draw(seen, path); say(el, `${astar ? 'A*' : 'BFS'} explored ${seen.size} cells; path length ${path.length - 1}.`); return; }
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
            const n = [p[0] + dx, p[1] + dy], nk = `${n}`;
            if (n[0] < 0 || n[1] < 0 || n[0] >= W || n[1] >= H || walls.has(nk)) continue;
            const ng = g[k] + 1;
            if (g[nk] === undefined || ng < g[nk]) { g[nk] = ng; prev[nk] = k; open.push([n, ng + hfn(n)]); }
          }
        }
        draw(seen); if (!open.length) clearInterval(timer);
      }, 30);
    };
    const $ = controls(el, '<button class="btn sm alt" data-a="0">Run BFS</button><button class="btn sm" data-a="1">Run A*</button>');
    el.querySelectorAll('[data-a]').forEach((b) => b.onclick = () => run(b.dataset.a === '1'));
    draw(); say(el, 'Amber = start, white = goal. Compare how many cells each algorithm explores.');
  },

  composite(el) {
    const steps = [['Patient data', 'Notes, labs and vitals flow in.'], ['Deep learning', 'Predicts 30-day readmission risk from notes + labs.'], ['Knowledge graph', 'Checks drug–drug and drug–condition interactions.'], ['Rules', 'Enforces clinical policy (follow-up within 7 days on anticoagulants). Overrides the model on conflict.'], ['Optimiser', 'Schedules follow-ups under clinic capacity.'], ['LLM', 'Writes a plain-language summary grounded in the facts above.']];
    const svg = h(`<svg viewBox="0 0 640 170">${steps.map((s, i) => `<g data-i="${i}" style="cursor:pointer"><rect x="${8 + i * 105}" y="50" width="94" height="66" rx="14" fill="rgba(45,212,191,.14)" stroke="#2DD4BF"/><text x="${55 + i * 105}" y="88" text-anchor="middle" fill="currentColor" font-size="12.5" font-weight="600">${s[0]}</text></g>${i < 5 ? `<path d="M${102 + i * 105} 83 h9" stroke="#9DB0C9" stroke-width="2" marker-end="url(#ar)"/>` : ''}`).join('')}
      <defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8z" fill="#9DB0C9"/></marker></defs><circle id="pulse" r="7" cy="40" fill="#F2B23D"/></svg>`);
    svg.style.color = C().text; el.append(svg);
    const pulse = svg.querySelector('#pulse'); let i = 0;
    const show = (k) => { i = k; svg.querySelectorAll('rect').forEach((r, j) => r.setAttribute('fill', j === k ? 'rgba(242,178,61,.3)' : 'rgba(45,212,191,.14)')); pulse.setAttribute('cx', 55 + k * 105); say(el, `${k + 1}. ${steps[k][0]} — ${steps[k][1]}`); };
    svg.querySelectorAll('g[data-i]').forEach((g) => g.onclick = () => show(+g.dataset.i));
    const $ = controls(el, '<button class="btn sm">Next component →</button>');
    $('button').onclick = () => show((i + 1) % steps.length); show(0);
  },

  rag(el) {
    const steps = ['Question: "Why does ReLU help deep networks?"', 'Embed the question into a vector (the white point).', 'Vector search: find the 3 nearest chunks (highlighted) by cosine similarity.', 'Augment: put the question + the 3 chunks + instructions into the prompt.', 'Generate: the LLM answers using only those chunks and cites them.'];
    const { x, w, h: ht } = canvas(el, 640, 300); const r = rng(3);
    const chunks = Array.from({ length: 26 }, (_, i) => ({ x: 0.08 + r() * 0.5, y: 0.1 + r() * 0.8, t: i < 3 ? 'ReLU' : '' }));
    chunks[0] = { x: 0.42, y: 0.32, t: 'ReLU' }; chunks[1] = { x: 0.47, y: 0.42, t: 'grad' }; chunks[2] = { x: 0.36, y: 0.4, t: 'sigm' };
    const q = { x: 0.43, y: 0.37 }; let s = 0;
    const draw = () => {
      x.clearRect(0, 0, w, ht); x.font = '12px Inter'; x.fillStyle = C().muted; x.fillText('Vector space of document chunks', 20, 18);
      chunks.forEach((c, i) => { x.beginPath(); x.arc(c.x * w, c.y * ht, 6, 0, 7); x.fillStyle = s >= 2 && i < 3 ? '#F2B23D' : 'rgba(45,212,191,.6)'; x.fill(); if (s >= 2 && i < 3) { x.strokeStyle = '#F2B23D'; x.beginPath(); x.moveTo(q.x * w, q.y * ht); x.lineTo(c.x * w, c.y * ht); x.stroke(); } });
      if (s >= 1) { x.beginPath(); x.arc(q.x * w, q.y * ht, 8, 0, 7); x.fillStyle = '#ECF2FA'; x.fill(); }
      const bx = 0.66 * w, by = 30; x.strokeStyle = C().line; x.strokeRect(bx, by, 0.32 * w, ht - 60);
      x.fillStyle = C().text; x.font = '600 13px Inter'; x.fillText(s >= 4 ? 'Answer' : 'Prompt', bx + 12, by + 22); x.font = '12px Inter'; x.fillStyle = C().muted;
      const lines = s < 3 ? ['(waiting for retrieval)'] : s === 3 ? ['Q: Why does ReLU help…', '[1] ReLU passes gradient 1', '[2] sigmoid ≤ 0.25 …', '[3] vanishing gradients…', 'Answer only from [1-3].'] : ['ReLU keeps gradients at 1', 'for active units [1], unlike', 'sigmoid whose derivative is', 'at most 0.25 [2], so deep', 'nets avoid vanishing', 'gradients [3].'];
      lines.forEach((l, i) => x.fillText(l, bx + 12, by + 46 + i * 20));
      say(el, `Step ${s + 1}/5 — ${steps[s]}`);
    };
    const $ = controls(el, '<button class="btn sm alt">Reset</button><button class="btn sm">Next step →</button>');
    el.querySelectorAll('.controls button')[0].onclick = () => { s = 0; draw(); };
    el.querySelectorAll('.controls button')[1].onclick = () => { s = Math.min(4, s + 1); draw(); };
    draw();
  },

  split(el) {
    const { x, w, h: ht } = canvas(el, 640, 220); let pts = Array.from({ length: 50 }, (_, i) => ({ i, set: null })); let seed = 1;
    const draw = () => {
      x.clearRect(0, 0, w, ht); x.font = '600 13px Inter'; x.fillStyle = C().muted;
      x.fillText('Training set (80%)', 20, 20); x.fillText('Test set (20%) — touch once, at the end', 440, 20);
      x.strokeStyle = C().line; x.strokeRect(10, 30, 410, 180); x.strokeRect(430, 30, 200, 180);
      let a = 0, b = 0;
      pts.forEach((p) => { const tr = p.set !== 'test'; const k = tr ? a++ : b++; const cx = tr ? 30 + (k % 10) * 39 : 450 + (k % 4) * 45; const cy = 55 + Math.floor(k / (tr ? 10 : 4)) * 34; x.beginPath(); x.arc(cx, cy, 11, 0, 7); x.fillStyle = p.set === 'test' ? '#ECF2FA' : p.set ? '#F2B23D' : 'rgba(45,212,191,.7)'; x.fill(); });
    };
    const $ = controls(el, '<button class="btn sm">Shuffle & split</button>');
    $('button').onclick = () => { const r = rng(seed++); const order = pts.map((p) => [r(), p]).sort((a, b) => a[0] - b[0]).map((z) => z[1]); order.forEach((p, k) => { p.set = k < 10 ? 'test' : 'train'; }); draw(); say(el, 'Shuffled, then 10 of 50 examples (20%) held out as the test set. A new shuffle gives a different split — fix the seed for reproducibility.'); };
    draw(); say(el, 'Each dot is one example (a row).');
  },

  gd(el) {
    const { x, w, h: ht } = canvas(el, 640, 300);
    const L = (v) => (v - 3) ** 2 + 1, dL = (v) => 2 * (v - 3);
    let v = -1.5, lr = 0.1, hist = [], timer;
    const X = (v) => ((v + 2.5) / 9) * w, Y = (l) => ht - 20 - (l / 27) * (ht - 40);
    const draw = () => {
      x.clearRect(0, 0, w, ht); x.strokeStyle = C().line; x.beginPath(); x.moveTo(0, ht - 20); x.lineTo(w, ht - 20); x.stroke();
      x.strokeStyle = '#2DD4BF'; x.lineWidth = 2.5; x.beginPath();
      for (let i = 0; i <= 200; i++) { const vv = -2.5 + (9 * i) / 200; i ? x.lineTo(X(vv), Y(L(vv))) : x.moveTo(X(vv), Y(L(vv))); }
      x.stroke(); x.lineWidth = 1;
      hist.forEach((p, i) => { if (i) { x.strokeStyle = 'rgba(255,196,107,.7)'; x.beginPath(); x.moveTo(X(hist[i - 1]), Y(L(hist[i - 1]))); x.lineTo(X(p), Y(L(p))); x.stroke(); } });
      x.beginPath(); x.arc(X(v), Y(Math.min(L(v), 27)), 9, 0, 7); x.fillStyle = '#F2B23D'; x.fill();
      x.fillStyle = C().muted; x.font = '12px Inter'; x.fillText('loss L(w) = (w − 3)² + 1   minimum at w = 3', 14, 18);
      say(el, `w = ${v.toFixed(3)}   loss = ${L(v).toFixed(3)}   gradient = ${dL(v).toFixed(3)}   steps = ${hist.length}${Math.abs(v) > 40 ? '  → diverged! learning rate too large' : ''}`);
    };
    const step = () => { hist.push(v); v = v - lr * dL(v); if (Math.abs(v) > 1e6) v = Math.sign(v) * 1e6; draw(); };
    const $ = controls(el, `<label style="margin:0">learning rate η <input type="range" min="0.01" max="1.1" step="0.01" value="0.1"> <b class="lr">0.10</b></label><button class="btn sm alt" data-s>Step</button><button class="btn sm" data-run>Run 20</button><button class="btn sm ghost" data-x>Reset</button>`);
    $('input').oninput = (e) => { lr = +e.target.value; $('.lr').textContent = lr.toFixed(2); };
    $('[data-s]').onclick = step; $('[data-x]').onclick = () => { clearInterval(timer); v = -1.5; hist = []; draw(); };
    $('[data-run]').onclick = () => { clearInterval(timer); let k = 0; timer = setInterval(() => { step(); if (++k >= 20) clearInterval(timer); }, 120); };
    draw();
  },

  tree(el) {
    const { x, w, h: ht } = canvas(el, 640, 360); const pts = moons(160, 0.22, 11); let d = 2;
    const draw = () => {
      const t = grow(pts, d, rng(1), false); x.clearRect(0, 0, w, ht); paintRegions(x, w, ht, (q) => pred(t, q)); dots(x, w, ht, pts);
      const acc = pts.filter((p) => (pred(t, p) > 0.5 ? 1 : 0) === p.c).length / pts.length;
      say(el, `max depth = ${d}   training accuracy = ${(acc * 100).toFixed(0)}%   ${d >= 7 ? '← boxes around single noisy points: overfitting' : d <= 1 ? '← one split: underfitting' : ''}`);
    };
    const $ = controls(el, '<label style="margin:0">max depth <input type="range" min="1" max="9" value="2"> <b class="d">2</b></label>');
    $('input').oninput = (e) => { d = +e.target.value; $('.d').textContent = d; draw(); };
    draw();
  },

  forest(el) {
    const { x, w, h: ht } = canvas(el, 640, 360); const pts = moons(160, 0.3, 5); let n = 1; const r = rng(9);
    const trees = Array.from({ length: 60 }, () => grow(pts.map(() => pts[Math.floor(r() * pts.length)]), 7, r, true));
    const draw = () => {
      const f = (q) => trees.slice(0, n).reduce((s, t) => s + (pred(t, q) > 0.5 ? 1 : 0), 0) / n;
      x.clearRect(0, 0, w, ht); paintRegions(x, w, ht, f); dots(x, w, ht, pts);
      say(el, `${n} tree${n > 1 ? 's' : ''} voting. ${n === 1 ? 'One bootstrapped tree: jagged and unstable.' : n < 10 ? 'The vote is smoothing the boundary…' : 'Shaded by vote share: a stable boundary from many decorrelated trees.'}`);
    };
    const $ = controls(el, '<label style="margin:0">number of trees <input type="range" min="1" max="60" value="1"> <b class="n">1</b></label>');
    $('input').oninput = (e) => { n = +e.target.value; $('.n').textContent = n; draw(); };
    draw();
  },

  threshold(el) {
    const { x, w, h: ht } = canvas(el, 640, 260); const r = rng(4); const g = () => { let s = 0; for (let i = 0; i < 6; i++) s += r(); return s / 6; };
    const neg = Array.from({ length: 400 }, () => Math.min(0.99, Math.max(0, g() * 0.9 - 0.08))), pos = Array.from({ length: 120 }, () => Math.min(0.99, Math.max(0, g() * 0.9 + 0.28)));
    let t = 0.5;
    const draw = () => {
      x.clearRect(0, 0, w, ht); const bins = 40, hist = (a) => { const b = Array(bins).fill(0); a.forEach((v) => b[Math.floor(v * bins)]++); return b; };
      const hn = hist(neg), hp = hist(pos), mx = Math.max(...hn, ...hp), bw = w / bins;
      hn.forEach((c, i) => { x.fillStyle = 'rgba(45,212,191,.55)'; x.fillRect(i * bw, ht - 30 - (c / mx) * (ht - 60), bw - 1, (c / mx) * (ht - 60)); });
      hp.forEach((c, i) => { x.fillStyle = 'rgba(242,178,61,.55)'; x.fillRect(i * bw, ht - 30 - (c / mx) * (ht - 60), bw - 1, (c / mx) * (ht - 60)); });
      x.strokeStyle = '#FFC46B'; x.lineWidth = 3; x.beginPath(); x.moveTo(t * w, 10); x.lineTo(t * w, ht - 30); x.stroke(); x.lineWidth = 1;
      x.fillStyle = C().muted; x.font = '12px Inter'; x.fillText('model score →', w - 100, ht - 10); x.fillText('teal = healthy, gold = sick', 10, 18);
      const TP = pos.filter((v) => v >= t).length, FN = pos.length - TP, FP = neg.filter((v) => v >= t).length, TN = neg.length - FP;
      const P = TP / (TP + FP || 1), R = TP / (TP + FN);
      say(el, `threshold ${t.toFixed(2)} → TP ${TP}  FP ${FP}  FN ${FN}  TN ${TN}   precision ${(P * 100).toFixed(0)}%   recall ${(R * 100).toFixed(0)}%   accuracy ${(((TP + TN) / 520) * 100).toFixed(0)}%`);
    };
    const $ = controls(el, '<label style="margin:0">threshold <input type="range" min="0.02" max="0.98" step="0.01" value="0.5"></label>');
    $('input').oninput = (e) => { t = +e.target.value; draw(); }; draw();
  },

  neuron(el) {
    const { x, w, h: ht } = canvas(el, 640, 320); const r = rng(2);
    const pts = Array.from({ length: 60 }, (_, i) => { const c = i % 2; return { x: c ? 0.55 + r() * 0.4 : 0.05 + r() * 0.4, y: c ? 0.05 + r() * 0.45 : 0.45 + r() * 0.5, c }; });
    let w1 = 0.2, w2 = 1, b = -0.5;
    const z = (p) => w1 * (p.x * 2 - 1) + w2 * (1 - p.y * 2) + b;
    const draw = () => {
      x.clearRect(0, 0, w, ht); paintRegions(x, w, ht, (q) => (z(q) > 0 ? 1 : 0)); dots(x, w, ht, pts);
      const acc = pts.filter((p) => (z(p) > 0 ? 1 : 0) === p.c).length / pts.length;
      say(el, `z = ${w1.toFixed(2)}·x₁ + ${w2.toFixed(2)}·x₂ + ${b.toFixed(2)}   accuracy ${(acc * 100).toFixed(0)}%   ${acc === 1 ? '✓ perfectly separated' : ''}`);
    };
    const $ = controls(el, `<label style="margin:0">w₁ <input data-k="w1" type="range" min="-2" max="2" step="0.05" value="${w1}"></label><label style="margin:0">w₂ <input data-k="w2" type="range" min="-2" max="2" step="0.05" value="${w2}"></label><label style="margin:0">b <input data-k="b" type="range" min="-2" max="2" step="0.05" value="${b}"></label><button class="btn sm">Train perceptron</button>`);
    el.querySelectorAll('input[data-k]').forEach((i) => i.oninput = () => { ({ w1, w2, b } = { w1: +el.querySelector('[data-k=w1]').value, w2: +el.querySelector('[data-k=w2]').value, b: +el.querySelector('[data-k=b]').value }); draw(); });
    $('button').onclick = () => { let k = 0; const t = setInterval(() => { for (const p of pts) { const e = p.c - (z(p) > 0 ? 1 : 0); w1 += 0.05 * e * (p.x * 2 - 1); w2 += 0.05 * e * (1 - p.y * 2); b += 0.05 * e; } el.querySelector('[data-k=w1]').value = w1; el.querySelector('[data-k=w2]').value = w2; el.querySelector('[data-k=b]').value = b; draw(); if (++k > 30) clearInterval(t); }, 90); };
    draw();
  },

  activations(el) {
    const { x, w, h: ht } = canvas(el, 640, 300);
    const erf = (v) => { const s = Math.sign(v), a = Math.abs(v), t = 1 / (1 + 0.3275911 * a); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
    const F = { ReLU: [(z) => Math.max(0, z), '#F2B23D'], 'Leaky ReLU': [(z) => (z > 0 ? z : 0.1 * z), '#FFC46B'], Sigmoid: [(z) => 1 / (1 + Math.exp(-z)), '#2DD4BF'], Tanh: [Math.tanh, '#2DD4BF'], GELU: [(z) => 0.5 * z * (1 + erf(z / Math.SQRT2)), '#ECF2FA'] };
    const on = new Set(['ReLU', 'Sigmoid']); let deriv = false, zz = 1;
    const X = (z) => ((z + 4) / 8) * w, Y = (v) => ht / 2 - v * (ht / 6);
    const draw = () => {
      x.clearRect(0, 0, w, ht); x.strokeStyle = C().line; x.beginPath(); x.moveTo(0, ht / 2); x.lineTo(w, ht / 2); x.moveTo(w / 2, 0); x.lineTo(w / 2, ht); x.stroke();
      const out = [];
      for (const [n, [f, col]] of Object.entries(F)) {
        if (!on.has(n)) continue; const g = deriv ? (z) => (f(z + 1e-3) - f(z - 1e-3)) / 2e-3 : f;
        x.strokeStyle = col; x.lineWidth = 2.5; x.beginPath(); for (let i = 0; i <= 160; i++) { const z = -4 + (8 * i) / 160; i ? x.lineTo(X(z), Y(g(z))) : x.moveTo(X(z), Y(g(z))); } x.stroke();
        x.beginPath(); x.arc(X(zz), Y(g(zz)), 5, 0, 7); x.fillStyle = col; x.fill(); out.push(`${n}${deriv ? "′" : ''}(${zz.toFixed(1)}) = ${g(zz).toFixed(3)}`);
      }
      x.lineWidth = 1; say(el, out.join('   ') + (deriv ? '   ← note sigmoid′ never exceeds 0.25; ReLU′ is exactly 1 for z > 0' : ''));
    };
    const $ = controls(el, `${Object.keys(F).map((n) => `<button class="btn sm ${on.has(n) ? '' : 'alt'}" data-f="${n}">${n}</button>`).join('')}<button class="btn sm alt" data-d>Show derivative</button><label style="margin:0">z <input type="range" min="-4" max="4" step="0.1" value="1"></label>`);
    el.querySelectorAll('[data-f]').forEach((b) => b.onclick = () => { on.has(b.dataset.f) ? on.delete(b.dataset.f) : on.add(b.dataset.f); b.classList.toggle('alt'); draw(); });
    $('[data-d]').onclick = (e) => { deriv = !deriv; e.target.textContent = deriv ? 'Show function' : 'Show derivative'; draw(); };
    $('input').oninput = (e) => { zz = +e.target.value; draw(); }; draw();
  },

  backprop(el) {
    const nodes = [['x = 2', 70, 50], ['w = 0.5', 70, 150], ['b = 0', 70, 250], ['z = wx + b', 250, 150], ['a = ReLU(z)', 420, 150], ['L = (a − 2)²', 595, 150]];
    const fwd = ['', '', '', 'z = 1.0', 'a = 1.0', 'L = 1.0'], bwd = ['', '∂L/∂w = −4', '∂L/∂b = −2', '∂L/∂z = −2', '∂L/∂a = −2', 'start: 1'];
    const svg = h(`<svg viewBox="0 0 680 300"><defs><marker id="a2" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8z" fill="#9DB0C9"/></marker></defs>
      ${[[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]].map(([a, b]) => `<line x1="${nodes[a][1] + 55}" y1="${nodes[a][2]}" x2="${nodes[b][1] - 55}" y2="${nodes[b][2]}" stroke="#9DB0C9" stroke-width="2" marker-end="url(#a2)"/>`).join('')}
      ${nodes.map((n, i) => `<g><rect x="${n[1] - 55}" y="${n[2] - 24}" width="110" height="48" rx="12" fill="rgba(45,212,191,.15)" stroke="#2DD4BF"/><text x="${n[1]}" y="${n[2] + 5}" text-anchor="middle" font-size="13" fill="currentColor" font-weight="600">${n[0]}</text><text class="f" data-i="${i}" x="${n[1]}" y="${n[2] - 32}" text-anchor="middle" font-size="12" fill="#F2B23D"></text><text class="b" data-i="${i}" x="${n[1]}" y="${n[2] + 42}" text-anchor="middle" font-size="12" fill="#ECF2FA"></text></g>`).join('')}</svg>`);
    svg.style.color = C().text; el.append(svg);
    const $ = controls(el, '<button class="btn sm green" data-f>Forward pass</button><button class="btn sm" data-b>Backward pass</button><button class="btn sm ghost" data-reset>Reset</button>');
    const set = (cls, arr) => arr.forEach((t, i) => setTimeout(() => { svg.querySelector(`.${cls}[data-i="${cls === 'b' ? 5 - i : i}"]`).textContent = arr[cls === 'b' ? 5 - i : i]; }, i * 350));
    $('[data-f]').onclick = () => { set('f', fwd); say(el, 'Forward: compute each value left to right. With y = 2 the loss is 1.'); };
    $('[data-b]').onclick = () => { set('b', bwd); say(el, 'Backward: multiply local derivatives right to left (chain rule). ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w = (−2)(1)(2) = −4.'); };
    $('[data-reset]').onclick = () => svg.querySelectorAll('.f,.b').forEach((t) => (t.textContent = ''));
    say(el, 'Run the forward pass, then the backward pass.');
  },

  lifecycle(el) {
    const st = [['Frame', 'Business goal → ML task → metric.'], ['Data', 'Ingest, validate, label, version.'], ['Experiment', 'Features + models, tracked runs.'], ['Train pipeline', 'Automated, reproducible training.'], ['Evaluate', 'Offline metrics, fairness, registry approval.'], ['Deploy', 'Batch or real-time; canary rollout.'], ['Monitor', 'Latency, drift, performance, cost.'], ['Retrain', 'Triggered by schedule or drift → back to training.']];
    const R = 115, cx = 320, cy = 160;
    const svg = h(`<svg viewBox="0 0 640 320"><circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="#1F3A63" stroke-width="2" stroke-dasharray="6 6"/>${st.map((s, i) => { const a = (i / st.length) * Math.PI * 2 - Math.PI / 2; return `<g data-i="${i}" style="cursor:pointer"><circle cx="${cx + R * Math.cos(a)}" cy="${cy + R * Math.sin(a)}" r="34" fill="rgba(255,196,107,.15)" stroke="#FFC46B"/><text x="${cx + R * Math.cos(a)}" y="${cy + R * Math.sin(a) + 4}" text-anchor="middle" font-size="11.5" font-weight="600" fill="currentColor">${s[0]}</text></g>`; }).join('')}<text x="${cx}" y="${cy + 5}" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">MLOps loop</text></svg>`);
    svg.style.color = C().text; el.append(svg); let i = 0;
    const show = (k) => { i = k; svg.querySelectorAll('g circle').forEach((c, j) => c.setAttribute('fill', j === k ? 'rgba(255,196,107,.45)' : 'rgba(255,196,107,.15)')); say(el, `${k + 1}. ${st[k][0]} — ${st[k][1]}`); };
    svg.querySelectorAll('g[data-i]').forEach((g) => g.onclick = () => show(+g.dataset.i));
    const $ = controls(el, '<button class="btn sm">Next stage →</button>'); $('button').onclick = () => show((i + 1) % st.length); show(0);
  },

  api(el) {
    const svg = h(`<svg viewBox="0 0 640 200"><g font-size="13" font-weight="600" fill="currentColor" text-anchor="middle">
      ${[['Client', 70], ['Validate (schema)', 250], ['Model', 430], ['Response', 580]].map(([t, x]) => `<rect x="${x - 62}" y="70" width="124" height="56" rx="14" fill="rgba(45,212,191,.12)" stroke="#2DD4BF"/><text x="${x}" y="103">${t}</text>`).join('')}</g>
      <circle id="pk" r="9" cx="70" cy="60" fill="#F2B23D"/><text id="res" x="580" y="160" text-anchor="middle" font-size="14" font-weight="700"></text></svg>`);
    svg.style.color = C().text; el.append(svg); const pk = svg.querySelector('#pk'), res = svg.querySelector('#res');
    const go = (valid) => {
      res.textContent = ''; pk.setAttribute('fill', valid ? '#F2B23D' : '#FF7A6B');
      const path = valid ? [70, 250, 430, 580] : [70, 250, 580]; let k = 0;
      const t = setInterval(() => { pk.setAttribute('cx', path[k]); if (++k >= path.length) { clearInterval(t); res.textContent = valid ? '200 OK  {"risk": 0.23}' : '422  "age must be 0-120"'; res.setAttribute('fill', valid ? '#F2B23D' : '#FF7A6B'); } }, 500);
      say(el, valid ? 'Valid input passes validation, reaches the model, and gets a prediction.' : 'Invalid input (age = −5) is rejected at the boundary — the model never sees it.');
    };
    controls(el, '<button class="btn sm green" data-v>Send valid request</button><button class="btn sm alt" data-i>Send age = −5</button>');
    el.querySelector('[data-v]').onclick = () => go(true); el.querySelector('[data-i]').onclick = () => go(false);
    say(el, 'Send a request through the service.');
  },

  drift(el) {
    const { x, w, h: ht } = canvas(el, 640, 260); let shift = 0, spread = 1; const bins = 10;
    const dens = (mu, sd) => { const b = Array.from({ length: bins }, (_, i) => { const v = -3 + (6 * (i + 0.5)) / bins; return Math.exp(-((v - mu) ** 2) / (2 * sd * sd)); }); const s = b.reduce((a, c) => a + c, 0); return b.map((v) => v / s); };
    const draw = () => {
      const q = dens(0, 1), p = dens(shift, spread), bw = w / bins;
      const psi = q.reduce((s, qi, i) => { const a = Math.max(p[i], 1e-6), e = Math.max(qi, 1e-6); return s + (a - e) * Math.log(a / e); }, 0);
      x.clearRect(0, 0, w, ht); const mx = Math.max(...q, ...p);
      q.forEach((v, i) => { x.fillStyle = 'rgba(45,212,191,.55)'; x.fillRect(i * bw + 4, ht - 20 - (v / mx) * (ht - 50), bw / 2 - 4, (v / mx) * (ht - 50)); });
      p.forEach((v, i) => { x.fillStyle = psi > 0.25 ? 'rgba(255,122,107,.7)' : psi > 0.1 ? 'rgba(255,196,107,.7)' : 'rgba(242,178,61,.7)'; x.fillRect(i * bw + bw / 2, ht - 20 - (v / mx) * (ht - 50), bw / 2 - 4, (v / mx) * (ht - 50)); });
      x.fillStyle = C().muted; x.font = '12px Inter'; x.fillText('teal = training baseline, gold (orange, red as PSI grows) = production this week (10 bins)', 10, 16);
      say(el, `PSI = ${psi.toFixed(3)} → ${psi < 0.1 ? 'stable' : psi < 0.25 ? 'moderate shift: investigate' : 'major shift: act (check pipeline, retrain)'}`);
    };
    const $ = controls(el, '<label style="margin:0">mean shift <input data-s type="range" min="-1.5" max="1.5" step="0.05" value="0"></label><label style="margin:0">spread <input data-p type="range" min="0.5" max="2" step="0.05" value="1"></label>');
    $('[data-s]').oninput = (e) => { shift = +e.target.value; draw(); }; $('[data-p]').oninput = (e) => { spread = +e.target.value; draw(); }; draw();
  },

  spark(el) {
    const { x, w, h: ht } = canvas(el, 640, 300); let phase = 0, t = 0, timer;
    const parts = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8'];
    const draw = () => {
      x.clearRect(0, 0, w, ht); x.font = '600 13px Inter';
      x.fillStyle = 'rgba(45,212,191,.2)'; x.strokeStyle = '#2DD4BF'; x.fillRect(250, 12, 140, 40); x.strokeRect(250, 12, 140, 40); x.fillStyle = C().text; x.fillText('Driver (plans DAG)', 262, 37);
      for (let e = 0; e < 4; e++) { const ex = 20 + e * 155; x.fillStyle = 'rgba(45,212,191,.12)'; x.strokeStyle = '#2DD4BF'; x.fillRect(ex, 100, 140, 180); x.strokeRect(ex, 100, 140, 180); x.fillStyle = C().text; x.fillText(`Executor ${e + 1}`, ex + 10, 120); }
      parts.forEach((p, i) => {
        const e = i % 4, slot = Math.floor(i / 4); const ex = 30 + e * 155, ey = 140 + slot * 60;
        const done = phase >= 1 && t > i * 4, sh = phase === 2;
        x.fillStyle = sh ? '#FFC46B' : done ? '#F2B23D' : 'rgba(255,255,255,.08)'; x.fillRect(ex, ey, 120, 44);
        x.fillStyle = done || sh ? '#0A1A33' : C().muted; x.fillText(sh ? `${p}: shuffle` : done ? `${p}: task ✓` : `${p}: waiting`, ex + 10, ey + 27);
      });
      if (phase === 2) { x.strokeStyle = 'rgba(255,196,107,.6)'; for (let i = 0; i < 10; i++) { x.beginPath(); x.moveTo(90 + (i % 4) * 155, 260); x.bezierCurveTo(200, 300, 400, 80, 90 + ((i + 2) % 4) * 155, 140); x.stroke(); } }
    };
    controls(el, '<button class="btn sm green" data-m>Run map (narrow)</button><button class="btn sm" data-s>reduceByKey (shuffle)</button>');
    el.querySelector('[data-m]').onclick = () => { clearInterval(timer); phase = 1; t = 0; timer = setInterval(() => { t++; draw(); if (t > 40) clearInterval(timer); }, 40); say(el, '8 partitions, 4 executors: each task processes one partition in parallel, no data moves between executors.'); };
    el.querySelector('[data-s]').onclick = () => { clearInterval(timer); phase = 2; draw(); say(el, 'A wide transformation: rows with the same key must move across the network to the same partition — the shuffle. This starts a new stage.'); };
    draw(); say(el, 'The driver plans; executors do the work.');
  },

  lazy(el) {
    const ops = [['parallelize(lines)', 0], ['flatMap(split)', 0], ['map(w → (w,1))', 0], ['reduceByKey(+)', 0], ['collect()', 1]];
    const box = h('<div class="grid" style="gap:8px"></div>'); el.append(box); let plan = [];
    const render = () => { box.innerHTML = `<div class="small muted">Plan (nothing executed yet): ${plan.length ? plan.map((p) => `<code>${p}</code>`).join(' → ') : '<i>empty</i>'}</div>`; };
    const $ = controls(el, ops.map(([o, a], i) => `<button class="btn sm ${a ? 'green' : 'alt'}" data-i="${i}">${a ? '▶ ' : '+ '}${o}</button>`).join('') + '<button class="btn sm ghost" data-reset>Reset</button>');
    el.querySelectorAll('[data-i]').forEach((b) => b.onclick = () => {
      const [o, a] = ops[+b.dataset.i];
      if (!a) { plan.push(o); render(); say(el, `Transformation added to the plan. Spark has still read 0 rows. (${plan.length} step${plan.length > 1 ? 's' : ''} queued)`); return; }
      if (plan.length < 4) { say(el, 'Add all four transformations first, then trigger the action.'); return; }
      render(); box.insertAdjacentHTML('beforeend', '<pre style="margin:0">[("spark", 2), ("is", 2), ("fast", 1), ("lazy", 1)]</pre>');
      say(el, 'collect() is an ACTION: only now does Spark optimise the whole plan and run it — reading the data once.');
    });
    $('[data-reset]').onclick = () => { plan = []; render(); say(el, 'Click transformations to build a plan, then the action.'); };
    render(); say(el, 'Click transformations to build a plan, then the action.');
  },

  catalyst(el) {
    const before = ['Project [hospital_id, avg_cost]', 'Aggregate by hospital_id', 'Filter year = 2025', 'Scan claims (ALL 40 columns, ALL years)'];
    const after = ['Project [hospital_id, avg_cost]', 'Aggregate by hospital_id', 'Scan claims (3 columns) PushedFilter: year = 2025'];
    const box = h('<div class="grid g2"></div>'); el.append(box); let opt = false;
    const tree = (rows, col) => rows.map((r, i) => `<div style="margin-left:${i * 18}px;padding:8px 12px;border-radius:10px;border:1px solid ${col};background:rgba(255,255,255,.03);margin-bottom:6px;font:13px var(--mono)">${i ? '└ ' : ''}${r}</div>`).join('');
    const draw = () => { box.innerHTML = `<div><div class="small muted" style="margin-bottom:6px">Logical plan (as written)</div>${tree(before, '#2DD4BF')}</div><div style="opacity:${opt ? 1 : 0.25}"><div class="small muted" style="margin-bottom:6px">Optimised plan (Catalyst)</div>${tree(after, '#F2B23D')}</div>`; };
    const $ = controls(el, '<button class="btn sm">Optimise with Catalyst</button>');
    $('button').onclick = () => { opt = !opt; draw(); say(el, opt ? 'Predicate pushdown moved the filter into the Parquet scan, and column pruning reads 3 columns instead of 40 — far less data read.' : 'The plan as you wrote it.'); };
    draw(); say(el, 'The plan as you wrote it.');
  },
};

export function mountVisual(el, id) {
  if (!V[id]) return false;
  el.innerHTML = ''; V[id](el); return true;
}
