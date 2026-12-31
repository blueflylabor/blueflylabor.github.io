(() => {
  const root = new URL('../../', document.currentScript.src);
  const el = id => document.getElementById(id);
  const status = el('offline-status');
  const download = el('offline-download');
  const clear = el('offline-clear');
  const engine = el('speech-engine');
  let worker, sequence = 0, pending = 0, audio, objectUrl;
  const clips = new Map();
  const dictionary = new Map();
  window.lookupGermanOffline = text => dictionary.get(text.trim().toLocaleLowerCase('de-DE'));
  Promise.all([
    fetch(new URL('assets/german-audio/dictionary.json', root)).then(r => r.json()),
    fetch(new URL('assets/german-audio/lessons.json', root)).then(r => r.json())
  ]).then(([words, lessons]) => {
    Object.entries(words).forEach(([word, meaning]) => dictionary.set(word.toLocaleLowerCase('de-DE'), meaning));
    lessons.forEach(item => dictionary.set(item.text.toLocaleLowerCase('de-DE'), item.zh));
  }).catch(() => {});

  function stop() {
    pending = ++sequence;
    if (audio) audio.pause();
    audio = null;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  window.localGermanSpeech = {
    stop,
    speak(text, speed) {
      stop();
      if (text.length > 2000) {
        showStatus('本地朗读每次最多 2000 字符，请分段播放', 'warning');
        return;
      }
      const id = pending;
      const cached = clips.get(text);
      const play = async wav => {
        if (id !== pending) return;
        objectUrl = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
        audio = new Audio(objectUrl);
        audio.playbackRate = Math.max(0.5, Math.min(1.5, speed));
        try { await audio.play(); if (id === pending) showStatus('正在播放本地德语语音', 'success'); }
        catch (error) { if (id === pending) showStatus(error.message, 'error'); }
      };
      if (cached) { play(cached); return; }
      if (!worker) {
        worker = new Worker(new URL('german/piper-worker.js', root));
        worker.onmessage = ({ data }) => {
          if (data.error) {
            if (data.id === pending) showStatus(data.error, 'error');
            return;
          }
          if (data.id !== pending) return;
          const item = jobs.get(data.id);
          if (!item) return;
          jobs.clear();
          if (clips.size >= 24) clips.delete(clips.keys().next().value);
          clips.set(item.text, data.wav);
          play(data.wav);
        };
        worker.onerror = () => {
          worker.terminate();
          worker = null;
          showStatus('本地语音引擎加载失败，请检查浏览器是否支持 WebAssembly', 'error');
        };
      }
      jobs.clear();
      jobs.set(id, { text });
      showStatus('正在本地生成德语语音…', 'info');
      worker.postMessage({ id, text });
    }
  };
  const jobs = new Map();

  if (!('serviceWorker' in navigator) || !window.isSecureContext) {
    status.textContent = '离线缓存需要 HTTPS 或 localhost。';
    download.disabled = clear.disabled = true;
    return;
  }

  const registration = navigator.serviceWorker.register(new URL('german-sw.js', root), {
    scope: new URL('german/', root).pathname
  });
  async function send(type, urls) {
    const reg = await registration;
    const active = reg.active || (await navigator.serviceWorker.ready).active;
    return new Promise((resolve, reject) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = ({ data }) => {
        if (data.state === 'progress') {
          status.textContent = '正在下载离线包 ' + data.done + ' / ' + data.total;
        } else {
          channel.port1.close();
          if (data.state === 'error') reject(new Error(data.message));
          else resolve(data.state);
        }
      };
      active.postMessage({ type, urls }, [channel.port2]);
    });
  }

  registration.then(() => send('STATUS')).then(state => {
    status.textContent = state === 'ready' ? '离线包已下载，可断网打开本页。' : '尚未下载离线包。';
    if (state === 'ready') {
      let preferred;
      try { preferred = localStorage.getItem('german-speech-engine'); } catch {}
      engine.value = preferred === 'browser' ? 'browser' : 'piper';
      engine.dispatchEvent(new Event('change'));
    }
  }).catch(() => { status.textContent = '无法启用离线缓存。'; });

  engine.addEventListener('change', () => {
    try { localStorage.setItem('german-speech-engine', engine.value); } catch {}
  });

  download.addEventListener('click', async () => {
    download.disabled = clear.disabled = true;
    try {
      const paths = [
        'german/', 'assets/js/german-speech.js', 'assets/js/german-offline.js',
        'german/piper-worker.js', 'assets/german-audio/lessons.json',
        'assets/german-audio/manifest.json', 'assets/german-audio/dictionary.json',
        'assets/piper/voice/de_DE-thorsten-medium.onnx',
        'assets/piper/voice/de_DE-thorsten-medium.onnx.json',
        'assets/piper/vendor/ort/ort.wasm.min.js',
        'assets/piper/vendor/ort/ort-wasm-simd.wasm',
        'assets/piper/vendor/phonemize/piper_phonemize.js',
        'assets/piper/vendor/phonemize/piper_phonemize.wasm',
        'assets/piper/vendor/phonemize/piper_phonemize.data'
      ].map(path => new URL(path, root).href);
      document.querySelectorAll('script[src], link[rel="stylesheet"], link[rel="icon"]').forEach(node => {
        const url = new URL(node.src || node.href, location.href);
        if (url.origin === location.origin) paths.push(url.href);
      });
      const manifest = await fetch(new URL('assets/german-audio/manifest.json', root)).then(r => r.json());
      Object.values(manifest).forEach(name => {
        if (/^[a-f0-9]{20}\.mp3$/.test(name)) paths.push(new URL('assets/german-audio/' + name, root).href);
      });
      if (navigator.storage?.persist) await navigator.storage.persist().catch(() => false);
      await send('DOWNLOAD', paths);
      engine.value = 'piper';
      engine.dispatchEvent(new Event('change'));
      status.textContent = '离线包已下载，已选择 Piper 本地语音。';
    } catch (error) {
      status.textContent = '下载失败，请检查网络和设备存储空间。' + error.message;
    } finally { download.disabled = clear.disabled = false; }
  });
  clear.addEventListener('click', async () => {
    try {
      await send('CLEAR');
      status.textContent = '离线缓存已清除。';
    } catch (error) { status.textContent = error.message; }
  });
})();
