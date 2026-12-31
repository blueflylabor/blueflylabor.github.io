const CACHE = 'german-lab-offline-v1';
const FILES = [
  './', './index.html', './style.css', './app.js', './i18n.js', './lessons.json',
  './materials/annotated/01-08-打招呼与自我介绍.md',
  './materials/annotated/09-11-动词变位.md',
  './materials/annotated/09-11-语序与提问.md',
  './materials/annotated/12-15-sein与haben.md',
  './materials/annotated/16-18-年龄与日常对话.md',
  './german/piper-worker.js',
  './assets/piper/voice/de_DE-thorsten-medium.onnx',
  './assets/piper/voice/de_DE-thorsten-medium.onnx.json',
  './assets/piper/vendor/ort/ort.wasm.min.js',
  './assets/piper/vendor/ort/ort-wasm-simd.wasm',
  './assets/piper/vendor/phonemize/piper_phonemize.js',
  './assets/piper/vendor/phonemize/piper_phonemize.wasm',
  './assets/piper/vendor/phonemize/piper_phonemize.data'
];
const marker = new URL('./offline-ready', self.registration.scope).href;
const modelPath = url => url.pathname.includes('/assets/piper/') || url.pathname.endsWith('/german/piper-worker.js');
self.addEventListener('install', event => event.waitUntil(self.skipWaiting()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  const offline = await caches.open(CACHE);
  for (const key of await caches.keys()) {
    if (!key.startsWith('german-lab-') || key === CACHE) continue;
    const old = await caches.open(key);
    if (await old.match(new URL('./offline-ready', self.registration.scope).href)) {
      for (const request of await old.keys()) {
        const response = await old.match(request);
        if (response) await offline.put(request, response);
      }
      await offline.put(marker, new Response('ready'));
    }
    await caches.delete(key);
  }
  await self.clients.claim();
})()));
self.addEventListener('message', event => {
  const port = event.ports[0];
  if (!port) return;
  event.waitUntil((async () => {
    try {
      if (event.data.type === 'clear') {
        await caches.delete(CACHE);
        port.postMessage({ state: 'empty' });
        return;
      }
      const cache = await caches.open(CACHE);
      if (event.data.type === 'status') {
        port.postMessage({ state: await cache.match(marker) ? 'ready' : 'empty' });
        return;
      }
      const voices = { piper: './assets/piper/voice/de_DE-thorsten-medium.onnx', 'kerstin-low': './assets/piper/voice/de_DE-kerstin-low.onnx', 'thorsten-high': './assets/piper/voice/de_DE-thorsten-high.onnx' };
      if (event.data.type === 'voices') {
        const selected = event.data.voice === 'all' ? Object.values(voices) : [voices[event.data.voice]];
        if (selected.some(value => !value)) throw new Error('请选择 Piper 音色');
        for (const path of selected) for (const suffix of (path.includes('thorsten-high') ? ['.part0', '.part1', '.part2', '.json'] : ['', '.json'])) {
          const url = new URL(path + suffix, self.registration.scope).href;
          const response = await fetch(url); if (!response.ok) throw new Error('音色下载失败'); await cache.put(url, response);
        }
        port.postMessage({ state: 'ready' }); return;
      }
      if (event.data.type !== 'download') throw new Error('未知操作');
      for (let i = 0; i < FILES.length; i++) {
        const url = new URL(FILES[i], self.registration.scope).href;
        const response = await fetch(url, { cache: 'reload' });
        if (!response.ok) throw new Error('下载失败 ' + response.status);
        await cache.put(url, response);
        port.postMessage({ state: 'progress', done: i + 1, total: FILES.length });
      }
      await cache.put(marker, new Response('ready'));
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
    const url = new URL(request.url);
    const cache = await caches.open(CACHE);
    const cached = await cache.match(request);
    if (modelPath(url) && cached) return cached;
    try {
      const response = await fetch(request);
      if (response.ok && (cached || modelPath(url))) await cache.put(request, response.clone());
      return response;
    } catch {
      return cached || Response.error();
    }
  })());
});
