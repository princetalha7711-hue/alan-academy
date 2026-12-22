// Python in the browser (Pyodide) inside a Web Worker, so an infinite loop in a
// student's code can be stopped instead of freezing the page.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
const WORKER = `
importScripts('${PYODIDE}pyodide.js');
const ready = loadPyodide({ indexURL: '${PYODIDE}' });
self.onmessage = async (e) => {
  const py = await ready;
  let out = '';
  py.setStdout({ batched: (s) => { out += s + '\\n'; } });
  py.setStderr({ batched: (s) => { out += s + '\\n'; } });
  try {
    if (e.data.packages) await py.loadPackagesFromImports(e.data.code);
    self.postMessage({ phase: 'running' }); // the time limit starts only now, after downloads
    const ns = py.globals.get('dict')();
    await py.runPythonAsync(e.data.code, { globals: ns });
    ns.destroy();
    self.postMessage({ ok: true, out });
  } catch (err) {
    const msg = String(err.message || err).split('\\n').filter((l) => !l.includes('/lib/python') && !l.includes('_pyodide')).join('\\n');
    self.postMessage({ ok: false, out: out + msg });
  }
};
self.postMessage({ ready: 'loading' });
ready.then(() => self.postMessage({ ready: true }));
`;

let worker, readyP;
function boot() {
  const w = worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: 'text/javascript' })));
  readyP = new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error('Python could not load. Check your connection and try again.')), 90000);
    w.addEventListener('message', function h(e) { if (e.data.ready === true) { clearTimeout(t); w.removeEventListener('message', h); res(); } });
    w.addEventListener('error', () => { clearTimeout(t); rej(new Error('Python could not load. Check your connection and try again.')); });
  });
}
let queue = Promise.resolve(); // one run at a time on the shared worker

// Runs code; resolves {ok, out}. timeout is counted after Python has loaded.
export function runPython(code, opts = {}) { const p = queue.then(() => run(code, opts)); queue = p.catch(() => {}); return p; }
async function run(code, { timeout = 10000, onStatus = () => {}, packages = false }) {
  if (!worker) boot();
  onStatus('Loading Python (first run takes a few seconds)…');
  try { await readyP; } catch (e) { worker?.terminate(); worker = null; return { ok: false, out: e.message }; }
  onStatus(packages ? 'Loading libraries (first time can take a minute on a slow connection)…' : 'Running…');
  const w = worker;
  return new Promise((res) => {
    const stop = (msg) => { w.terminate(); if (worker === w) worker = null; res({ ok: false, out: msg }); };
    // Downloads get a generous limit of their own; the run limit starts when the code itself starts.
    let t = setTimeout(() => stop('Libraries took too long to download. Check your connection and run again.'), 180000);
    w.onmessage = (e) => {
      if (e.data.ready) return;
      if (e.data.phase === 'running') { clearTimeout(t); onStatus('Running…'); t = setTimeout(() => stop(`Stopped after ${timeout / 1000}s of running. Is there an infinite loop?`), timeout); return; }
      clearTimeout(t); res(e.data);
    };
    w.postMessage({ code, packages });
  });
}
