// Keyword search (BM25) over passages from openly licensed books, so Alan can quote a real book and say where.
// ponytail: plain BM25 over ~8,400 passages built at cold start; switch to pgvector if students' questions need meaning, not words.
import PASSAGES from './_bookdata.js';

export const BOOK_SOURCES = {
  d2l: { title: 'Dive into Deep Learning', by: 'Zhang, Lipton, Li, Smola', licence: 'CC BY-SA 4.0' },
  thinkpython: { title: 'Think Python (3rd edition)', by: 'Allen B. Downey', licence: 'CC BY-NC-SA 4.0' },
  thinkstats: { title: 'Think Stats (3rd edition)', by: 'Allen B. Downey', licence: 'CC BY-NC-SA 4.0' },
  spark: { title: 'Apache Spark documentation', by: 'The Apache Software Foundation', licence: 'Apache 2.0' },
};
// Books that suit each track rank a little higher for its students.
const PREFER = { ds: ['thinkstats', 'thinkpython'], ml: ['d2l', 'thinkstats'], dl: ['d2l'], ai: ['d2l'], mle: ['thinkpython'], spark: ['spark'] };
// No-derivatives books (ML Systems, Python Data Science Handbook, the NLTK book) were removed on 23 Dec 2026: our shortened passages are changed copies.

const STOP = new Set('a an and are as at be by can do does for from has have how i if in into is it its me my of on or so that the their then there these this to was what when where which who why will with you your we our not no but than also just about between more most very use using used get make like want need tell explain please help understand difference does doing done'.split(' '));
const words = (s) => String(s).toLowerCase().match(/[a-z][a-z0-9+#]*/g)?.filter((w) => w.length > 1 && !STOP.has(w)) || [];

let IDX = null;
function build() {
  const df = new Map(), docs = PASSAGES.map((p) => {
    const tf = new Map(); const ws = [...words(`${p.c} ${p.s} ${p.s}`), ...words(p.t)];
    ws.forEach((w) => tf.set(w, (tf.get(w) || 0) + 1)); tf.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1));
    return { tf, len: ws.length };
  });
  const avg = docs.reduce((a, d) => a + d.len, 0) / docs.length;
  return { df, docs, avg, n: docs.length, heads: PASSAGES.map((p) => new Set(words(`${p.c} ${p.s}`))) };
}

export function searchBooks(query, { track, k = 2 } = {}) {
  IDX ||= build();
  const q = [...new Set(words(query))]; if (!q.length) return [];
  const { df, docs, avg, n, heads } = IDX, pref = new Set(PREFER[track] || []);
  const idf = q.map((w) => [w, Math.log(1 + (n - (df.get(w) || 0) + 0.5) / ((df.get(w) || 0) + 0.5))]).filter(([w]) => df.get(w));
  if (idf.length < 2) return []; // a greeting or one word is not a question a book answers
  const scored = [];
  docs.forEach((d, i) => {
    let s = 0, hit = 0;
    for (const [w, f] of idf) { const t = d.tf.get(w); if (t) { hit++; s += f * ((t * 2.2) / (t + 1.2 * (0.25 + 0.75 * (d.len / avg)))); } }
    // Strong matches only: most of the question's words, and at least one of them in the chapter or section title (or every word somewhere in the passage).
    if (hit >= Math.max(2, Math.ceil(idf.length * 0.6)) && (hit === idf.length || idf.some(([w]) => heads[i].has(w)))) scored.push([s * (pref.has(PASSAGES[i].b) ? 1.3 : 1) * (/^(exercises?|glossary|summary|discussion|ask a virtual assistant|upgrading|migration guide|release notes)/i.test(PASSAGES[i].s) ? 0 : 1), i]);
  });
  scored.sort((a, b) => b[0] - a[0]);
  const best = scored[0]?.[0] || 0, out = [], seen = new Set();
  for (const [s, i] of scored) {
    if (out.length >= k || s <= 0 || s < best * 0.6) break;
    const p = PASSAGES[i], key = `${p.b}|${p.c}`; if (seen.has(key)) continue; seen.add(key);
    out.push({ ...p, book: BOOK_SOURCES[p.b] });
  }
  return out;
}

// Self-check: node api/_booksearch.js
if (import.meta.url === `file://${process.argv[1]}`) {
  const t = (q, tr, want) => { const r = searchBooks(q, { track: tr }); console.log((r[0]?.b ?? null) === want ? 'PASS' : 'FAIL', q, '->', r.map((x) => `${x.b}: ${x.c} / ${x.s}`).join(' | ')); };
  t('why does dropout reduce overfitting in a neural network', 'dl', 'd2l');
  t('how do I cache a dataframe in spark', 'spark', 'spark');
  t('what is a shuffle and why is groupByKey slow', 'spark', null); // weak match: better no link than a wrong one
  t('how should I monitor data drift after deploying a model', 'mle', null);
  t('tokenize text into words for a language model', 'ai', 'd2l');
  t('hi', 'ml', null);
  t('who won the cricket world cup final', 'ml', null);
  t('what is a p-value in hypothesis testing', 'ds', 'thinkstats');
}
