/* Offline German page and voice package. Bump when bundled assets change. */
const CACHE = 'german-learning-v1';
self.addEventListener('install', event => event.waitUntil(self.skipWaiting()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  for (const name of await caches.keys()) {
    if (name.startsWith('german-learning-') && name !== CACHE) await caches.delete(name);
  }
  await self.clients.claim();
})()));

self.addEventListener('message', event => {
  const port = event.ports[0];
  if (!port) return;
  event.waitUntil((async () => {
    try {
      if (event.data.type === 'CLEAR') {
        await caches.delete(CACHE);
        port.postMessage({ state: 'empty' });
        return;
      }
      const cache = await caches.open(CACHE);
      if (event.data.type === 'STATUS') {
        const marker = await cache.match(new URL('__german_offline_ready__', self.registration.scope).href);
        port.postMessage({ state: marker ? 'ready' : 'empty' });
        return;
      }
      if (event.data.type !== 'DOWNLOAD') throw new Error('未知操作');
      const urls = [...new Set(event.data.urls)].filter(url => new URL(url).origin === self.location.origin);
      for (let i = 0; i < urls.length; i++) {
        const response = await fetch(urls[i], { cache: 'reload' });
        if (!response.ok) throw new Error('下载失败 ' + response.status);
        await cache.put(urls[i], response);
        port.postMessage({ state: 'progress', done: i + 1, total: urls.length });
      }
      await cache.put(new URL('__german_offline_ready__', self.registration.scope).href, new Response('ready'));
      port.postMessage({ state: 'ready' });
    } catch (error) {
      port.postMessage({ state: 'error', message: error.message });
    }
  })());
});

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET' || new URL(request.url).origin !== self.location.origin) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    if (request.mode === 'navigate') {
      try { return await fetch(request); }
      catch { return (await cache.match(request, { ignoreSearch: true })) || Response.error(); }
    }
    return (await cache.match(request)) || fetch(request);
  })());
});
