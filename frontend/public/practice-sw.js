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
  if (url.pathname !== "/" && url.pathname !== "/offline/") return;
  // Use the same address online and offline. The legacy bookmark still works.
  e.respondWith((async () => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 4500);
    try {
      const response = await fetch(req, {signal:controller.signal});
      if (response.ok || response.status < 500) return response;
      return (await caches.match("/offline/", {cacheName:shell})) || response;
    } catch {
      return (await caches.match("/offline/", {cacheName:shell})) || Response.error();
    } finally { clearTimeout(timeout); }
  })());
});
