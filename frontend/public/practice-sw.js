// Only static, versioned files and the practice entry. Never cache API responses here.
const shell = "df-practice-shell-1";
self.addEventListener("install", e => e.waitUntil(self.skipWaiting()));
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  const req = e.request, url = new URL(req.url);
  if (url.origin !== self.location.origin || req.method !== "GET") return;
  if (url.pathname.startsWith("/assets/") || url.pathname === "/manifest.json") {
    e.respondWith(caches.open(shell).then(async c => (await c.match(req)) || fetch(req)));
    return;
  }
  if (req.mode !== "navigate") return;
  if (url.pathname === "/offline/") {
    e.respondWith(caches.open(shell).then(async c => (await c.match("/offline/")) || fetch(req)));
  } else if (url.pathname === "/") {
    e.respondWith(fetch(req).catch(() => Response.redirect(new URL("/offline/",url).href)));
  }
});
