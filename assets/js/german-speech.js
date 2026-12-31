/* Optional premium speech. Credentials for the provider stay on the server. */
(() => {
  const engine = document.getElementById('speech-engine');
  const config = document.getElementById('speech-config');
  let request;
  let audio;
  let objectUrl;
  let generation = 0;
  const cache = new Map();
  const audioRoot = new URL('../german-audio/', document.currentScript.src);
  let recordings = {};
  fetch(new URL('manifest.json', audioRoot))
    .then(response => response.ok ? response.json() : {})
    .then(data => { recordings = data; })
    .catch(() => {});

  document.getElementById('load-audio-lesson').addEventListener('click', async () => {
    try {
      const response = await fetch(new URL('lessons.json', audioRoot));
      if (!response.ok) throw new Error('练习加载失败');
      const lessons = await response.json();
      document.getElementById('input-text').value = lessons.map(item => item.text + ' ' + item.zh).join('\n');
      document.getElementById('file-info').style.display = 'none';
      renderText();
    } catch (error) {
      showStatus(error.message, 'error');
    }
  });

  engine.addEventListener('change', () => {
    stopSpeech();
    config.hidden = engine.value !== 'eleven';
  });

  function stopSpeech() {
    generation++;
    window.localGermanSpeech?.stop();
    if (request) request.abort();
    request = null;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (audio) audio.pause();
    audio = null;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  document.getElementById('speech-stop').addEventListener('click', stopSpeech);

  window.speak = async function(text, rate) {
    text = String(text || '').trim();
    if (!text) return;
    stopSpeech();
    const current = generation;
    const speed = rate || Number(document.getElementById('rate').value);
    const recording = Object.prototype.hasOwnProperty.call(recordings, text) && recordings[text];
    if (typeof recording === 'string' && /^[a-f0-9]{20}\.mp3$/.test(recording)) {
      audio = new Audio(new URL(recording, audioRoot).href);
      audio.playbackRate = Math.max(0.5, Math.min(1.5, speed));
      try {
        await audio.play();
      } catch {
        if (current === generation) {
          stopSpeech();
          browserSpeak(text, speed);
        }
      }
      return;
    }
    if (engine.value === 'browser') {
      browserSpeak(text, speed);
      return;
    }
    if (engine.value === 'piper') {
      if (!window.localGermanSpeech) { showStatus('本地语音模块未加载', 'error'); return; }
      window.localGermanSpeech.speak(text, speed);
      return;
    }
    const endpoint = document.getElementById('speech-endpoint').value.trim();
    const token = document.getElementById('speech-token').value;
    try {
      const url = new URL(endpoint);
      if (url.protocol !== 'https:' || !token) throw new Error('请填写 HTTPS 代理地址和访问令牌');
      if (text.length > 2000) throw new Error('单次最多朗读 2000 个字符，请分句播放');
      const key = JSON.stringify([url.href, token, text]);
      let blob = cache.get(key);
      if (!blob) {
        request = new AbortController();
        showStatus('正在生成自然语音…', 'info');
        const response = await fetch(url.href, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + token },
          body: JSON.stringify({ text }),
          signal: request.signal
        });
        if (!response.ok) throw new Error('语音代理请求失败（' + response.status + '）');
        blob = await response.blob();
        if (current !== generation) return;
        if (cache.size >= 32) cache.delete(cache.keys().next().value);
        cache.set(key, blob);
      }
      if (current !== generation) return;
      objectUrl = URL.createObjectURL(blob);
      audio = new Audio(objectUrl);
      audio.playbackRate = Math.max(0.5, Math.min(1.5, speed));
      await audio.play();
      showStatus('正在播放自然语音', 'success');
    } catch (error) {
      if (current === generation && error.name !== 'AbortError') {
        showStatus(error.message || '语音播放失败', 'error');
      }
    }
  };

  window.speakLine = function(line) {
    const parts = Array.from(line.querySelectorAll('.word, .punct'));
    let text = '';
    parts.forEach(part => {
      if (part.classList.contains('word')) text += (text ? ' ' : '') + part.textContent;
      else text += part.textContent;
    });
    window.speak(text);
  };
})();
