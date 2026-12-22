// Draws the LaTeX that Alan writes. KaTeX outputs MathML, which every current browser shows without extra CSS or fonts.
let katex = null, loading;
export const loadMath = () => (loading ||= import('https://cdn.jsdelivr.net/npm/katex@0.16.47/dist/katex.mjs').then((k) => { katex = k.default; }).catch(() => { loading = null; }));
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const draw = (tex, big) => {
  const t = tex.trim();
  if (!katex) return `<code>${esc(t)}</code>`; // offline: readable, never broken
  return katex.renderToString(t, { output: 'mathml', displayMode: big, throwOnError: false, trust: false, maxExpand: 200 });
};
// \[ \] and $$ $$ are display formulas, \( \) is inline. A single $ counts only around a LaTeX command, so prices stay prices.
const BIG = /^(?:\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$)/, SMALL = /^(?:\\\(([\s\S]+?)\\\)|\$(?=[^$\n]*[\\^_])(\S(?:[^$\n]*\S)?)\$)/;
const START = /\\\[|\\\(|\$/;
export const mathExtensions = [
  { name: 'mathBlock', level: 'block', start: (s) => { const i = s.search(/\\\[|\$\$/); return i < 0 ? undefined : i; },
    tokenizer(s) { const m = BIG.exec(s); if (m) return { type: 'mathBlock', raw: m[0], tex: m[1] ?? m[2] }; },
    renderer: (t) => `<div class="math">${draw(t.tex, true)}</div>` },
  { name: 'math', level: 'inline', start: (s) => { const i = s.search(START); return i < 0 ? undefined : i; },
    tokenizer(s) { const b = BIG.exec(s), m = b || SMALL.exec(s); if (m) return { type: 'math', raw: m[0], tex: m[1] ?? m[2], big: !!b }; },
    renderer: (t) => (t.big ? `<span class="math">${draw(t.tex, true)}</span>` : draw(t.tex, false)) },
];
