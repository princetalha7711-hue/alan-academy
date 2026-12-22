// In-app PDF reading with pdf.js (from the jsDelivr CDN). Page text is extracted so Alan can
// explain the page and write check questions about it.
let lib;
async function pdfjs() {
  if (!lib) {
    lib = await import('https://cdn.jsdelivr.net/npm/pdfjs-dist@6.2.108/build/pdf.min.mjs');
    lib.GlobalWorkerOptions.workerSrc = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@6.2.108/build/pdf.worker.min.mjs';
  }
  return lib;
}

export async function openPdf(url) {
  const { getDocument } = await pdfjs();
  return getDocument({ url, isEvalSupported: false }).promise;
}

// Renders page n; cancels any render still running on the canvas. Resolves false if superseded.
const tasks = new WeakMap();
export async function renderPage(doc, n, canvas, width) {
  tasks.get(canvas)?.cancel();
  const page = await doc.getPage(n);
  const base = page.getViewport({ scale: 1 });
  const scale = (width / base.width) * Math.min(window.devicePixelRatio || 1, 2);
  const vp = page.getViewport({ scale });
  tasks.get(canvas)?.cancel();
  canvas.width = vp.width; canvas.height = vp.height;
  const task = page.render({ canvas, canvasContext: canvas.getContext('2d'), viewport: vp });
  tasks.set(canvas, task);
  try { await task.promise; return true; } catch (e) { if (e?.name === 'RenderingCancelledException') return false; throw e; }
}

const textCache = new Map();
export async function pageText(doc, n) {
  const key = `${doc.fingerprints?.[0]}:${n}`;
  if (!textCache.has(key)) {
    const tc = await (await doc.getPage(n)).getTextContent();
    textCache.set(key, tc.items.map((i) => i.str + (i.hasEOL ? '\n' : ' ')).join('').replace(/[ \t]+/g, ' ').trim());
  }
  return textCache.get(key);
}
