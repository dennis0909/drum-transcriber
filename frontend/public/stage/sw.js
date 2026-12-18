// Only intercept the stage reader. No API, audio, library or network fallback.
self.addEventListener("install",e=>e.waitUntil(self.skipWaiting()));
self.addEventListener("activate",e=>e.waitUntil(self.clients.claim()));
self.addEventListener("fetch",e=>{
  const url=new URL(e.request.url);
  if(url.origin!==self.location.origin || url.pathname!=="/stage/reader.html") return;
  e.respondWith((async()=>{
    const cache=await caches.open("drumforge-stage-v1");
    for(const key of ["current","backup"]){
      const r=await cache.match("/stage/"+key);
      if(!r) continue;
      const bytes=await r.clone().arrayBuffer();
      const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("");
      if(digest===r.headers.get("X-Show-Hash")) return r;
    }
    return new Response("缺少完整演出譜，請開啟預先下載的備援檔。",{status:503,headers:{"Content-Type":"text/plain;charset=utf-8"}});
  })());
});
