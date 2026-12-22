// Motion layer: scroll reveals, split-word headlines, count-up numerals, parallax,
// figure line-drawing, a live hero field and pointer spotlights. Everything is
// skipped under prefers-reduced-motion, and nothing here is needed for the page to work.
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

const AUTO = '.course-tile, .display, .h1, .h2, .lede, .card, .cover-card, .stats > div, .steps4 > div, .figure, .callout, .check, .objectives, .faq details, .list-row, .level, .visual, .lab, .feed-card, .kv > div, .pagehead, .module-row';

function splitWords(el) {
  if (el.dataset.split || el.children.length > 2) return; // leave rich headings alone
  el.dataset.split = '1';
  const words = el.textContent.trim().split(/\s+/);
  el.setAttribute('aria-label', el.textContent.trim());
  el.innerHTML = words.map((w, i) => `<span class="w" aria-hidden="true"><span style="transition-delay:${i * 45}ms">${w.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]))}</span></span>`).join(' ');
}

function countUp(el) {
  const raw = el.dataset.count ?? el.firstChild?.textContent ?? '';
  const target = parseFloat(String(raw).replace(/,/g, ''));
  if (!isFinite(target) || el.dataset.counted) return;
  el.dataset.counted = '1';
  const dec = (String(raw).split('.')[1] || '').length, node = el.firstChild;
  if (!node || node.nodeType !== 3) return;
  const t0 = performance.now(), dur = 1400;
  const step = (t) => { const k = Math.min(1, (t - t0) / dur), e = 1 - (1 - k) ** 4; node.textContent = (target * e).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

function drawFigure(fig) {
  fig.querySelectorAll('svg path, svg line, svg polyline, svg circle, svg rect').forEach((p, i) => {
    let len = 0; try { len = p.getTotalLength(); } catch { return; }
    if (!len || len > 6000) return;
    p.style.strokeDasharray = len; p.style.strokeDashoffset = len;
    p.style.transition = `stroke-dashoffset 1.1s cubic-bezier(.2,.7,.2,1) ${Math.min(i * 25, 700)}ms`;
    requestAnimationFrame(() => requestAnimationFrame(() => { p.style.strokeDashoffset = 0; }));
    setTimeout(() => { p.style.strokeDasharray = ''; p.style.strokeDashoffset = ''; }, 2200 + i * 25);
  });
}

// Count a numeral up to v now (used when data arrives after the page drew).
export function countTo(el, v) { if (reduce) return; el.dataset.count = v; delete el.dataset.counted; countUp(el); }

let io;
export function animate(root = document) {
  if (reduce) { root.querySelectorAll('[data-rv]').forEach((e) => e.classList.add('in')); return; }
  io ||= new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    const el = e.target; io.unobserve(el);
    el.classList.add('in');
    el.querySelectorAll?.('.num').forEach(countUp); if (el.matches('.num')) countUp(el);
    if (el.matches('.figure')) drawFigure(el);
  }), { threshold: 0.12, rootMargin: '0px 0px -6% 0px' });
  const els = [...root.querySelectorAll(AUTO)].filter((e) => !e.dataset.rv && !e.closest('.panel, .sheet'));
  // Siblings in the same container stagger.
  const seen = new Map();
  els.forEach((el) => {
    if (el.matches('.display, .h1')) splitWords(el);
    const k = seen.get(el.parentElement) || 0; seen.set(el.parentElement, k + 1);
    el.dataset.rv = el.matches('.display, .h1') ? 'words' : 'up';
    el.style.setProperty('--d', `${Math.min(k, 8) * 70}ms`);
    io.observe(el);
  });
}

// Backgrounds marked data-parallax drift slower than the page.
let parallaxEls = [];
export function parallax(root = document) {
  if (reduce) return;
  parallaxEls = [...root.querySelectorAll('[data-parallax]')];
}
if (!reduce) {
  let ticking = false;
  addEventListener('scroll', () => {
    if (ticking) return; ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      for (const el of parallaxEls) {
        const r = el.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight) continue;
        const k = (r.top + r.height / 2 - innerHeight / 2) / innerHeight;
        el.style.setProperty('--py', `${(k * -40 * (+el.dataset.parallax || 1)).toFixed(1)}px`);
      }
    });
  }, { passive: true });
  // Spotlight that follows the pointer on dark panels and cards.
  addEventListener('pointermove', (e) => {
    const el = e.target.closest?.('.spot'); if (!el) return;
    const r = el.getBoundingClientRect();
    el.style.setProperty('--mx', `${e.clientX - r.left}px`); el.style.setProperty('--my', `${e.clientY - r.top}px`);
  }, { passive: true });
}

// A live flow field: thin particles drifting along a slowly changing vector field.
export function heroField(canvas) {
  if (!canvas || reduce) return () => {};
  const x = canvas.getContext('2d'); let w, h, dpr, raf, t = 0, visible = true;
  const N = innerWidth < 700 ? 420 : 900, P = [];
  const size = () => { dpr = Math.min(devicePixelRatio || 1, 1.5); w = canvas.clientWidth; h = canvas.clientHeight; canvas.width = w * dpr; canvas.height = h * dpr; x.setTransform(dpr, 0, 0, dpr, 0, 0); };
  size();
  for (let i = 0; i < N; i++) P.push({ x: Math.random() * w, y: Math.random() * h, l: Math.random() * 200, c: Math.random() });
  const ro = new ResizeObserver(size); ro.observe(canvas);
  const vis = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) loop(); }); vis.observe(canvas);
  const ang = (px, py) => Math.sin(px * 0.0021 + t * 0.15) * 1.6 + Math.cos(py * 0.0027 - t * 0.12) * 1.3 + Math.sin((px + py) * 0.0012 + t * 0.07);
  function loop() {
    if (!visible) return;
    t += 0.016;
    x.fillStyle = 'rgba(11,14,20,0.08)'; x.fillRect(0, 0, w, h);
    x.lineWidth = 0.8;
    for (const p of P) {
      const a = ang(p.x, p.y), nx = p.x + Math.cos(a) * 1.1, ny = p.y + Math.sin(a) * 1.1;
      x.strokeStyle = p.c > 0.82 ? 'rgba(227,155,45,0.55)' : p.c > 0.45 ? 'rgba(142,162,255,0.35)' : 'rgba(233,230,222,0.22)';
      x.beginPath(); x.moveTo(p.x, p.y); x.lineTo(nx, ny); x.stroke();
      p.x = nx; p.y = ny; p.l -= 1;
      if (p.l < 0 || nx < 0 || ny < 0 || nx > w || ny > h) { p.x = Math.random() * w; p.y = Math.random() * h; p.l = 80 + Math.random() * 220; }
    }
    raf = requestAnimationFrame(loop);
  }
  loop();
  return () => { cancelAnimationFrame(raf); ro.disconnect(); vis.disconnect(); };
}

// Buttons lean slightly toward the pointer.
if (!reduce && matchMedia('(pointer: fine)').matches) {
  addEventListener('pointermove', (e) => {
    const b = e.target.closest?.('.btn.magnet'); if (!b) return;
    const r = b.getBoundingClientRect();
    b.style.transform = `translate(${((e.clientX - r.left) / r.width - 0.5) * 6}px, ${((e.clientY - r.top) / r.height - 0.5) * 6}px)`;
  }, { passive: true });
  addEventListener('pointerout', (e) => { const b = e.target.closest?.('.btn.magnet'); if (b && !b.contains(e.relatedTarget)) b.style.transform = ''; });
}
