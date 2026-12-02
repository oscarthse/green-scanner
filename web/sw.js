/* Green Scanner service worker: the app works with no signal once it has been opened once.
   - App shell (page, model code, fonts, scanner library, icons): cached on install.
   - Model data (data/ and data_v2/): cached the first time the app loads it, then served from
     the cache and refreshed in the background, so a re-export shows up on the next visit.
   - Live Open Food Facts lookups (other origin) are never cached: the app says it is offline. */
const CACHE = "green-scanner-v1";  // keep in sync with saveDataOffline() in index.html
const SHELL = [
  "./", "index.html", "model.js", "manifest.webmanifest", "vendor/zxing.min.js",
  "icons/icon-192.png", "icons/icon-512.png",
  "vendor/fonts/inter-latin-400-normal.woff2", "vendor/fonts/inter-latin-500-normal.woff2",
  "vendor/fonts/inter-latin-600-normal.woff2", "vendor/fonts/inter-latin-700-normal.woff2",
  "vendor/fonts/space-grotesk-latin-500-normal.woff2", "vendor/fonts/space-grotesk-latin-600-normal.woff2",
  "vendor/fonts/space-grotesk-latin-700-normal.woff2",
];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;  // OFF lookups: network only
  const isData = /\/data(_\w+)?\//.test(url.pathname);
  const isPage = url.pathname.endsWith("/") || url.pathname.endsWith(".html") || url.pathname.endsWith(".js") ||
                 url.pathname.endsWith(".webmanifest");
  if (isPage) {
    // network first, so code changes appear at once; the cached copy when offline
    e.respondWith(fetch(e.request).then(r => { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r; })
      .catch(() => caches.match(e.request, {ignoreSearch: true})));
    return;
  }
  // data and assets: cache first (works offline), refresh data in the background
  e.respondWith(caches.match(e.request).then(hit => {
    const net = fetch(e.request).then(r => { if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); } return r; });
    if (hit) { if (isData) net.catch(() => {}); return hit; }
    return net;
  }));
});
