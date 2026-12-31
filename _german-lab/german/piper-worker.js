/* Local German synthesis. All URLs resolve within the website. */
const base = new URL('../assets/piper/', self.location.href);

let enginePromise;
function loadEngine(voiceId) {
  if (!enginePromise) {
    enginePromise = (async () => {
      importScripts(
        new URL('vendor/ort/ort.wasm.min.js', base).href,
        new URL('vendor/phonemize/piper_phonemize.js', base).href
      );
      ort.env.wasm.wasmPaths = new URL('vendor/ort/', base).href;
      ort.env.wasm.numThreads = 1;
      const remote = { 'thorsten-high': 'thorsten/high/de_DE-thorsten-high.onnx', 'kerstin-low': 'kerstin/low/de_DE-kerstin-low.onnx' };
      const voice = remote[voiceId] ? new URL('voice/' + remote[voiceId].split('/').pop(), base) : new URL('voice/de_DE-thorsten-medium.onnx', base);
      const modelResponse = voiceId === 'thorsten-high' ? Promise.all([0,1,2].map(async index => { const response = await fetch(voice.href + '.part' + index); if (!response.ok) throw new Error('音色分块加载失败'); return response.arrayBuffer(); })).then(parts => new Response(new Blob(parts))) : fetch(voice);
      const responses = await Promise.all([modelResponse, fetch(voice.href + '.json')]);
      if (responses.some(r => !r.ok)) throw new Error('德语模型加载失败');
      const [model, config] = await Promise.all([responses[0].arrayBuffer(), responses[1].json()]);
      const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
      let lines = [];
      const phonemizer = await createPiperPhonemize({
        print: line => lines.push(JSON.parse(line)),
        printErr: line => console.warn(line),
        locateFile: name => new URL('vendor/phonemize/' + name, base).href
      });
      return { session, config, phonemizer, lines: () => lines, reset: () => { lines = []; } };
    })().catch(error => { enginePromise = null; throw error; });
  }
  return enginePromise;
}

async function synthesize(text, voiceId) {
  const { session, config, phonemizer, lines, reset } = await loadEngine(voiceId);
  reset();
  const exit = phonemizer.callMain([
    '--espeak_data', '/espeak-ng-data', '--language', config.espeak.voice,
    '--input', JSON.stringify([{ text }])
  ]);
  if (exit !== 0) throw new Error('德语音素转换失败');
  const eos = config.phoneme_id_map['$'][0];
  const sequences = [];
  for (const item of lines()) {
    let ids = [];
    for (const id of item.phoneme_ids) {
      ids.push(id);
      if (id === eos) { sequences.push(ids); ids = []; }
    }
    if (ids.length) sequences.push(ids);
  }
  if (!sequences.length) throw new Error('没有生成音素');
  const rate = config.audio.sample_rate;
  const inf = config.inference || {};
  const chunks = [];
  for (const ids of sequences) {
    const feeds = {
      input: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
      input_lengths: new ort.Tensor('int64', BigInt64Array.of(BigInt(ids.length)), [1]),
      scales: new ort.Tensor('float32', Float32Array.of(
        inf.noise_scale ?? 0.5, inf.length_scale ?? 1, inf.noise_w ?? 0.333
      ), [3])
    };
    const result = await session.run(feeds);
    chunks.push(result.output.data, new Float32Array(Math.round(rate * 0.18)));
  }
  const count = chunks.reduce((n, chunk) => n + chunk.length, 0);
  const buffer = new ArrayBuffer(44 + count * 2);
  const view = new DataView(buffer);
  const write = (offset, str) => [...str].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  write(0, 'RIFF'); view.setUint32(4, 36 + count * 2, true); write(8, 'WAVE'); write(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, 'data'); view.setUint32(40, count * 2, true);
  let offset = 44;
  for (const chunk of chunks) for (const sample of chunk) {
    view.setInt16(offset, Math.max(-1, Math.min(1, sample)) * 32767, true);
    offset += 2;
  }
  return buffer;
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const wav = await synthesize(data.text, data.voice);
      self.postMessage({ id: data.id, wav }, [wav]);
    } catch (error) {
      self.postMessage({ id: data.id, error: error.message || '本地语音生成失败' });
    }
  });
};
