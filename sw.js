// Offline shell: cache the app's own files; network-first so updates land immediately.
const CACHE = 'alan-v2';
const SHELL = ['/', '/index.html', '/styles.css', '/config.js', '/js/app.js', '/js/visuals.js', '/js/reader.js', '/js/py.js', '/js/icons.js', '/js/motion.js', '/img/hero.webp', '/content/courses.js', '/content/lessons-a.js', '/content/lessons-b.js', '/content/library.js', '/icon.svg'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k))))); self.clients.claim(); });
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.startsWith('/api/')) return;
  e.respondWith(fetch(e.request).then((r) => { const c = r.clone(); caches.open(CACHE).then((x) => x.put(e.request, c)); return r; }).catch(() => caches.match(e.request).then((r) => r || caches.match('/index.html'))));
});
