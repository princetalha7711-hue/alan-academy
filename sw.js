// Offline shell: cache the app's own files; network-first so updates land immediately.
const CACHE = 'alan-v58';
const SHELL = ['/', '/index.html', '/welcome.html', '/welcome.css', '/js/welcome.js', '/js/gate.js', '/js/vendor/three-0.128.min.js', '/img/welcome/alan-front.webp', '/img/welcome/alan-side.webp', '/img/welcome/alan-face.webp', '/img/welcome/alan-still.webp', '/styles.css', '/config.js', '/js/app.js', '/js/ncourse.js', '/preview/courses.json', '/preview/pf-lesson.js', '/js/majors.js', '/content/majors.js', '/js/visuals.js', '/js/reader.js', '/js/py.js', '/js/icons.js', '/content/courses.js', '/content/library.js', '/content/research.js', '/content/glance.js', '/content/projects/index.js', '/js/svg.js', '/js/math.js', '/js/alanbody.js', '/img/alan-rig.svg', '/icon.svg', '/img/course-ds.webp', '/img/course-ai.webp', '/img/course-ml.webp', '/img/course-dl.svg', '/img/course-mle.webp', '/img/course-spark.svg', '/img/course-python.svg'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE && !k.startsWith('keep-')).map((k) => caches.delete(k))))); self.clients.claim(); });
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.startsWith('/api/')) return;
  e.respondWith(fetch(e.request).then((r) => { const c = r.clone(); caches.open(CACHE).then((x) => x.put(e.request, c)); return r; }).catch(() => caches.match(e.request).then((r) => r || caches.match('/index.html'))));
});
// Reminders to finish the Python projects. js/majors.js writes what to say; nothing is shown once the projects are done.
async function remind() {
  const box = await caches.open('keep-reminder'), r = await box.match('/reminder').then((x) => x && x.json()); if (!r || Date.now() - r.shown < 20 * 36e5) return;
  await self.registration.showNotification(r.title, { body: r.body, icon: '/icon.svg', tag: 'remind', data: { url: r.url } });
  await box.put('/reminder', new Response(JSON.stringify({ ...r, shown: Date.now() })));
}
self.addEventListener('periodicsync', (e) => { if (e.tag === 'remind') e.waitUntil(remind()); });
self.addEventListener('message', (e) => { if (e.data === 'remind') e.waitUntil(remind()); });
self.addEventListener('notificationclick', (e) => { e.notification.close(); const url = e.notification.data?.url || '/'; e.waitUntil(self.clients.matchAll({ type: 'window' }).then((c) => (c[0] ? c[0].navigate(url).then((w) => w.focus()) : self.clients.openWindow(url)))); });
