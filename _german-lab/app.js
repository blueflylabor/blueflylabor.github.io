const $ = id => document.getElementById(id.replace(/^#/, ''));
const progress = $('#download-progress');
const settings = $('#settings');
let course = [];
let quiz = [];
let activeLesson = '';
let showTranslation = true;
let playGeneration = 0;
let speechWorker;
let speechId = 0;
let player;
let playerUrl;
let playDone;
let activeRow = null;
let systemVoices = [];
const pending = new Map();
const generated = new Map();
const seen = new Set();

function getStore(key, fallback) {
  try {
    const value = localStorage.getItem('german-lab-' + key);
    return value ? JSON.parse(value) : fallback;
  } catch { return fallback; }
}
function setStore(key, value) {
  try { localStorage.setItem('german-lab-' + key, JSON.stringify(value)); return true; } catch { return false; }
}
function applyTheme(theme, save = true) {
  const value = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = value;
  const button = $('#theme-toggle');
  if (button) {
    button.textContent = value === 'dark' ? '☀' : '☾';
    button.setAttribute('aria-label', value === 'dark' ? '切换到亮色模式' : '切换到暗色模式');
    button.setAttribute('aria-pressed', String(value === 'dark'));
  }
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', value === 'dark' ? '#101612' : '#183c42');
  if (save) {
    try { localStorage.setItem('german-lab-theme', value); } catch {}
  }
}
function getSaved() {
  const value = getStore('saved', []);
  return Array.isArray(value) ? value.filter(item => typeof item === 'string') : [];
}
function flash(message = '今日已练习 ' + seen.size + ' 项') {
  $('#read-count').textContent = String(seen.size);
  $('#progress').style.width = Math.min(100, seen.size * 10) + '%';
  $('#read-count').setAttribute('aria-label', message);
}
let readingBatch = 0;
function stopPlayback() {
  playGeneration++;
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  if (player) {
    player.pause();
    player.removeAttribute('src');
    player = null;
  }
  if (playerUrl) URL.revokeObjectURL(playerUrl);
  playerUrl = null;
  if (playDone) playDone();
  playDone = null;
  if (activeRow) activeRow.classList.remove('is-playing');
  activeRow = null;
}
function makeWorker() {
  if (speechWorker) return speechWorker;
  speechWorker = new Worker(new URL('./german/piper-worker.js', location.href));
  speechWorker.onmessage = ({ data }) => {
    const job = pending.get(data.id);
    if (!job) return;
    pending.delete(data.id);
    if (data.error) { job.reject(new Error(data.error)); return; }
    if (generated.size >= 24) generated.delete(generated.keys().next().value);
    generated.set(job.text, data.wav);
    job.resolve(data.wav);
  };
  speechWorker.onerror = () => {
    for (const job of pending.values()) job.reject(new Error('本地语音引擎无法启动，请重新加载页面后重试。'));
    pending.clear();
    speechWorker.terminate();
    speechWorker = null;
  };
  return speechWorker;
}
function synthesize(text) {
  if (generated.has(text)) return Promise.resolve(generated.get(text));
  const id = ++speechId;
  return new Promise((resolve, reject) => {
    pending.set(id, { text, resolve, reject });
    makeWorker().postMessage({ id, text, voice: $('#voice-select').value });
  });
}
function sampleDate() {
  const date = new Date();
  return [date.getFullYear(), String(date.getMonth() + 1).padStart(2, '0'), String(date.getDate()).padStart(2, '0')].join('-');
}
async function speak(text, row) {
  const clean = text.trim();
  if (!clean) return;
  if (clean.length > 2000) { $('#status').textContent = '单次朗读最多 2000 字符。'; return; }
  stopPlayback();
  const generation = playGeneration;
  if (row) {
    activeRow = row;
    row.classList.add('is-playing');
  }
  $('#status').textContent = '正在本地生成语音…';
  const voiceChoice = $('#voice-select')?.value || 'piper';
  if (voiceChoice.startsWith('system:')) {
    const voice = systemVoices.find(item => 'system:' + item.voiceURI === voiceChoice);
    if (!voice || !('speechSynthesis' in window)) {
      $('#status').textContent = '所选系统音色暂不可用，请重新选择。';
      if (activeRow) activeRow.classList.remove('is-playing');
      activeRow = null;
      return;
    }
    const utterance = new SpeechSynthesisUtterance(clean);
    utterance.voice = voice;
    utterance.lang = voice.lang || 'de-DE';
    utterance.rate = Number($('#speed').value);
    utterance.onstart = () => { if (generation === playGeneration) $('#status').textContent = '正在使用设备德语音色朗读'; };
    utterance.onend = () => {
      if (generation !== playGeneration) return;
      if (activeRow) activeRow.classList.remove('is-playing');
      activeRow = null;
      $('#status').textContent = '播放完成';
    };
    utterance.onerror = () => {
      if (generation !== playGeneration) return;
      if (activeRow) activeRow.classList.remove('is-playing');
      activeRow = null;
      $('#status').textContent = '系统音色播放失败，请切回 Piper 或换一个音色。';
    };
    await new Promise(resolve => { const end = utterance.onend; const error = utterance.onerror; utterance.onend = () => { end(); resolve(); }; utterance.onerror = () => { error(); resolve(); }; playDone = resolve; window.speechSynthesis.speak(utterance); });
    return;
  }
  try {
    const wav = await synthesize(clean);
    if (generation !== playGeneration) return;
    playerUrl = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
    player = new Audio(playerUrl);
    player.playbackRate = Number($('#speed').value);
    $('#status').textContent = '正在播放德语语音';
    await new Promise((resolve, reject) => {
      playDone = resolve;
      player.onended = resolve;
      player.onerror = () => reject(new Error('音频播放失败。'));
      player.play().catch(reject);
    });
    playDone = null;
    if (playerUrl) URL.revokeObjectURL(playerUrl);
    playerUrl = null;
    player = null;
    if (generation === playGeneration) {
      if (activeRow) activeRow.classList.remove('is-playing');
      activeRow = null;
      $('#status').textContent = '播放完成';
    }
  } catch (error) {
    if (generation === playGeneration) {
      stopPlayback();
      $('#status').textContent = error.message;
    }
  }
}
function refreshVoiceOptions() {
  const select = $('#voice-select');
  if (!select || !('speechSynthesis' in window)) return;
  const preferred = getStore('voice', 'piper');
  systemVoices = window.speechSynthesis.getVoices().filter(voice => /^de(?:[-_]|$)/i.test(voice.lang) && voice.localService === true);
  select.replaceChildren(new Option('Piper Thorsten · 中等品质 · 离线', 'piper'));
  [['thorsten-high', 'Thorsten · 高品质 · 首次约 114 MB'], ['kerstin-low', 'Kerstin · 轻量品质 · 首次约 63 MB']].forEach(([id, label]) => select.add(new Option(label, id)));
  systemVoices.forEach(voice => {
    select.add(new Option(voice.name + ' · 系统本地 · ' + voice.lang, 'system:' + voice.voiceURI));
  });
  select.value = [...select.options].some(option => option.value === preferred) ? preferred : 'piper';
  $('#voice-note').textContent = systemVoices.length
    ? '找到 ' + systemVoices.length + ' 款已安装的本地德语音色。系统音色的音质与可用发音人由设备决定；Piper Thorsten 可离线使用。'
    : '当前浏览器没有报告已安装的本地德语音色。Piper Thorsten 中等品质可离线使用。';
}
function randomize(values) {
  const result = values.slice();
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
function markRead(text) {
  if (!text) return;
  const today = getStore('seen', { date: sampleDate(), texts: [] });
  const texts = today.date === sampleDate() && Array.isArray(today.texts) ? today.texts : [];
  if (!texts.includes(text)) {
    texts.push(text);
    setStore('seen', { date: sampleDate(), texts });
  }
  seen.clear();
  (today.date === sampleDate() ? texts : [text]).forEach(value => seen.add(value));
  flash();
}
function speakTracked(text, row) {
  readingBatch++;
  markRead(text);
  speak(text, row);
}
// Reuse ICU's German segmenters across lessons. Keep offsets for punctuation.
const segmenter = granularity => typeof Intl.Segmenter === 'function'
  ? new Intl.Segmenter('de', {granularity}) : null;
const deSentence = segmenter('sentence');
const deWord = segmenter('word');

function sentencesOf(text) {
  const sentences = deSentence ? Array.from(deSentence.segment(text), s => s.segment)
    : text.split(/(?<=[.!?])\s+/u);
  return sentences.map(s => s.trim()).filter(Boolean);
}
function germanTokens(text) {
  const tokens = [];
  const spans = deWord ? deWord.segment(text) : text.matchAll(/[\p{L}\p{M}\d]+(?:['’][\p{L}\p{M}\d]+)*/gu);
  for (const span of spans) {
    if (span.isWordLike === false) continue;
    const value = span.segment ?? span[0];
    const last = tokens.at(-1);
    const gap = last && text.slice(last.end,span.index);
    const clock = gap === ':' && /^\d{1,2}$/.test(last.word) && /^\d{2}$/.test(value);
    if (clock || (last && /^[-‑'’]$/.test(gap))) {
      last.word += text.slice(last.end,span.index) + value;
      last.end = span.index + value.length;
    } else tokens.push({word:value, start:span.index, end:span.index+value.length});
  }
  return tokens;
}
function clauseTexts(text) {
  return sentencesOf(text).flatMap(sentence => {
    const tokens = germanTokens(sentence);
    const cuts = [0];
    tokens.forEach(({start,word},i) => {
      if (!i) return;
      const gap = sentence.slice(tokens[i-1].end,start);
      const next = tokens[i+1]?.word || '';
      const connector = /^(weil|ob|dass|wenn|als|damit|obwohl|bevor|nachdem|während|falls|aber|denn|sondern|ich|du|wir|sie|er|es|ihr)$/i;
      if (/[!?;]/.test(gap) || (gap.includes(',') && connector.test(word)) ||
          (/^(und|oder)$/i.test(word) && /^(ich|du|wir|sie|er|es|ihr)$/i.test(next))) cuts.push(start);
    });
    return cuts.map((start,i) => sentence.slice(start,cuts[i+1]).trim());
  });
}
// Local, conservative chunking for German learner text.
function germanChunks(text, annotation) {
  const clean = word => word.toLowerCase().replace(/^[^\p{L}\d]+|[^\p{L}\d]+$/gu, '');
  const modal = /^(?:muss|musst|müssen|müsst|kann|kannst|könn\w*|könnt\w*|möchte\w*|will|willst|woll\w*|soll\w*|darf|darfst|dürf\w*)$/;
  const finite = word => modal.test(word) || /^(?:bin|bist|ist|sind|seid|war|waren|hat|hast|habt|habe|haben|werde|wird|werden|geht['’]s|liest|isst|fährt|läuft|abläuft|sprichst|spricht|gibt|lass|(?:stimm|geh|komm|lern|wohn|arbeit|spiel|mach|beginn|denk|studier|heiß|erklär|öffn|besprech|bestell|plan|fahr|frag|kauf|koch|besuch|brauch|bring|bleib|steh|les|sprech|trink|ess|schreib|treff|wart|schau|hör|end|find|seh|lieg|schlaf|fahr|meld|lauf)(?:e|st|t|et|est|en))$/.test(word);
  const subject = /^(ich|du|er|sie|es|wir|ihr|das)$/;
  const det = /^(?:d(?:er|ie|as|em|en|es)|(?:ein|kein|mein|dein|sein|ihr|unser|eur|dies)(?:e|er|en|em|es)?)$/;
  const prep = /^(?:in|im|ins|am|an|auf|aus|mit|bei|nach|vor|von|vom|zu|zum|zur|für|über|ohne|um|bis|seit|ab|durch|unter|neben)$/;
  const time = /^(?:heute|gestern|morgen|jetzt|bald|gerade|später|früh|abend|mittag|nachmittag|vormittag|nacht|wochenende|montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag|uhr)$/;
  const clock = /^(?:\d+(?::\d+)?|eins?|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|fünfzehn|dreißig|halb|viertel|uhr)$/;
  const sub = /^(weil|ob|dass|wenn|als|damit|obwohl|bevor|nachdem|während|bis|falls)$/;
  const custom = (annotation?.parts || []).map(p => [p.text.split(/\s+/).map(clean), p.role]).sort((a,b)=>b[0].length-a[0].length);
  const segments = clauseTexts(text);
  // A fronted subordinate clause is followed by the finite verb of the main clause.
  return segments.flatMap(segment => {
    const tokens = germanTokens(segment);
    const words = tokens.map(({start},i) => segment.slice(i ? start : 0,tokens[i+1]?.start).trim());
    const boundary = words.findIndex((word, i) => word.endsWith(',') && finite(clean(words[i+1] || '')));
    return boundary >= 0 ? [words.slice(0,boundary+1).join(' '), words.slice(boundary+1).join(' ')] : [segment];
  }).map(segment => {
    const tokens = germanTokens(segment);
    const raw = tokens.map(t => t.word), w = raw.map(clean), parts = [];
    if (!raw.length) return {parts:[[segment,'词语']],note:''};
    const dependent = sub.test(w[0]) && w.length > 2 && (finite(w.at(-1)) || /(?:t|en|st|e)$/.test(w.at(-1)));
    let v = dependent ? w.length-1 : w.findIndex(finite);
    if (v < 0) {
      // Only infer unfamiliar verbs when the ending agrees with a nearby pronoun.
      const endings = {__proto__:null, ich:/e$/, du:/st$/, er:/t$/, es:/t$/, wir:/en$/, ihr:/t$/, sie:/(?:t|en)$/};
      v = w.findIndex((word,k) => !time.test(word) && !prep.test(word) && !det.test(word) &&
        (k === 0 || !/^\p{Lu}/u.test(raw[k])) && (endings[w[k-1]]?.test(word) || endings[w[k+1]]?.test(word)));
    }
    const frame = v >= 0 && (modal.test(w[v]) || /^(werde|wird|werden|lass)$/.test(w[v]));
    let i = 0, hasSubject = false;
    function take(end, role) {
      parts.push([segment.slice(i ? tokens[i].start : 0,tokens[end]?.start).trim(),role]);
      if (role.includes('主语')) hasSubject = true;
      i = end;
    }
    function nounEnd(start) {
      let j = start;
      if (det.test(w[j])) j++;
      while (j < start+4 && /^[a-zäöü].*(?:e|en|er|es|em)$/.test(raw[j]) && !finite(w[j]) && !prep.test(w[j])) j++;
      return /^\p{Lu}/u.test(raw[j] || '') ? j+1 : start;
    }
    while (i < raw.length) {
      const a = w[i], b = w[i+1];
      const marked = custom.find(([words]) => words.every((word,k)=>word===w[i+k]));
      if (marked && (marked[0].length > 1 || !prep.test(a))) take(i+marked[0].length,marked[1]);
      else if (i===0 && dependent) take(i+1,'从属连词');
      else if (/^(aber|und|oder|denn|sondern)$/.test(a)) take(i+1,'并列连词');
      else if (i===v) take(i+1,dependent?'句末动词':modal.test(a)?'情态动词':'变位动词');
      else if (a==='um' && b==='wie' && w[i+2]==='viel' && w[i+3]==='uhr') take(i+4,'疑问短语');
      else if (/^(wie|was|wo|wer|wann|woher|wohin|warum)$/.test(a)) take(i+(a==='wie' && /^(alt|spät|viel|lange|oft)$/.test(b)?2:1),'疑问词');
      else if (a==='so' && w[i+2]==='wie' && w[i+3]==='möglich') take(i+4,'方式');
      else if (a==='viertel' && /^(nach|vor)$/.test(b) && clock.test(w[i+2])) take(i+3,'时间');
      else if ((a==='um' && clock.test(b)) || (clock.test(a) && b==='uhr')) {
        let j=i+1; while(clock.test(w[j])) j++;
        take(j,'时间');
      } else if (prep.test(a) && b) {
        const end = Math.max(nounEnd(i+1), i+2);
        take(end,time.test(w[end-1])?'时间':'介词短语');
      } else if (time.test(a)) take(i+(/^(heute|morgen|gestern)$/.test(a) && time.test(b)?2:1),'时间');
      else if (det.test(a) && nounEnd(i)>i) take(nounEnd(i),!hasSubject && v>=0 && (i<v || i===v+1) && !subject.test(w[v+1])?'主语':'名词短语');
      else if (subject.test(a) && !hasSubject && v>=0 && !(a==='ihr' && w.includes('es'))) take(i+1,'主语');
      else if (a==='etwas' && (/^\p{Lu}/u.test(raw[i+1]||'') || b==='zeit')) take(i+2,'名词短语');
      else if (/^(zusammen|allein|gemeinsam|gern|gerne)$/.test(a)) take(i+1,'方式');
      else if (/^(mir|dir|ihm|ihnen|mich|dich|sich|uns|euch|ihr)$/.test(a)) take(i+1,'代词');
      else if (frame && i>v && (i===w.length-1 || /^(und|oder)$/.test(b)) && /(?:en|eln|ern)$/.test(a) && !/^\p{Lu}/u.test(raw[i])) take(i+1,'动词原形');
      else take(i+1,'词语');
    }
    const note = dependent ? '从句 · 留意句末变位动词' : parts.some(([,role]) => role==='动词原形') ? '动词框架 · 留意变位动词和动词原形' :
      v===0 && segment.endsWith('?') ? '一般疑问句 · 变位动词在前' : v>=0 ? '观察主语与变位动词的位置' : '按原文练习';
    return {parts,note:annotation?.rule || note};
  });
}
function studyBlocks(clauses, mode = 'phrase', explain = false) {
  const box = document.createElement('div');
  box.className = 'study-blocks';
  box.dataset.mode = explain ? 'grammar' : mode;
  for (const {note, parts} of clauses) {
    const line = document.createElement('div');
    line.className = 'study-line';
    const units = mode === 'clause' ? [[parts.map(([de]) => de).join(' '), '分句']] :
      mode === 'word' ? parts.flatMap(([de]) => germanTokens(de).map(({word}) => [word, '单词'])) : parts;
    for (const [de, role] of units) {
      const button = document.createElement('button');
      button.type = 'button';
      button.lang = 'de';
      button.className = 'study-piece';
      button.dataset.kind = /动词/.test(role) ? 'verb' : /主语/.test(role) ? 'subject' :
        /连词|疑问/.test(role) ? 'link' : /时间/.test(role) ? 'time' : 'other';
      button.textContent = de;
      button.title = role;
      if (explain && mode === 'phrase') {
        const tag = document.createElement('small');
        tag.lang = 'zh-CN';
        tag.textContent = role;
        button.append(tag);
      }
      button.onclick = () => speakTracked(de);
      line.append(button);
    }
    box.append(line);
    if (explain) {
      const hint = document.createElement('p');
      hint.textContent = note;
      box.append(hint);
    }
  }
  return box;
}

const modes = [['word','词'],['phrase','短语'],['clause','分句']];
function readingControls(list, refresh) {
  const bar = document.createElement('div');
  bar.className = 'unit-actions';
  const label = document.createElement('strong');
  label.textContent = '点读单位';
  bar.append(label);
  const key = 'mode-' + list.id;
  const saved = getStore(key,'phrase');
  list.dataset.mode = modes.some(([mode]) => mode === saved) ? saved : 'phrase';
  for (const [mode,title] of modes) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = title;
    button.setAttribute('aria-pressed',String(mode === list.dataset.mode));
    button.onclick = () => {
      list.dataset.mode = mode;
      setStore(key,mode);
      for (const item of bar.querySelectorAll('button')) item.setAttribute('aria-pressed',String(item===button));
      refresh();
    };
    bar.append(button);
  }
  list.before(bar);
}
readingControls($('#sentence-list'),renderSentences);
readingControls($('#dialogue-lines'),renderDialogue);

function sentenceRow(text, translation, index, annotation = null, mode = $('#sentence-list').dataset.mode) {
  const row = document.createElement('article');
  row.className = 'sentence-row-wrap';
  const line = document.createElement('div');
  line.className = 'sentence-row';
  const num = document.createElement('span');
  num.className = 'sentence-number';
  num.textContent = String(index + 1).padStart(2, '0');
  const copy = document.createElement('div');
  copy.className = 'sentence-copy';
  const german = document.createElement('div');
  german.className = 'german-text';
  german.lang = 'de';
  const clauses = germanChunks(text, annotation);
  german.append(studyBlocks(clauses,mode));
  const zh = document.createElement('div');
  zh.className = 'translation-text';
  zh.hidden = !showTranslation;
  zh.textContent = translation || '';
  copy.append(german, zh);
  const play = document.createElement('button');
  play.type = 'button'; play.className = 'row-action'; play.title = '朗读整句';
  play.setAttribute('aria-label', '朗读整句 ' + text); play.textContent = '▶';
  play.addEventListener('click', () => speakTracked(text, row));
  const grammar = document.createElement('button');
  grammar.type = 'button'; grammar.className = 'row-action grammar-action'; grammar.title = '语法分析';
  grammar.setAttribute('aria-label', '分析语法 ' + text); grammar.textContent = '文';
  grammar.setAttribute('aria-expanded','false');
  grammar.addEventListener('click', () => {
    const expanded = grammar.getAttribute('aria-expanded') !== 'true';
    german.replaceChildren(studyBlocks(clauses,expanded ? 'phrase' : mode,expanded));
    grammar.setAttribute('aria-expanded',String(expanded));
    grammar.classList.toggle('active', expanded);
  });
  const savedWords = getSaved();
  const save = document.createElement('button');
  save.type = 'button';
  save.className = 'row-action save-row' + (savedWords.includes(text) ? ' saved' : '');
  save.title = savedWords.includes(text) ? '取消收藏' : '收藏句子';
  save.setAttribute('aria-label', save.title);
  save.textContent = savedWords.includes(text) ? '★' : '☆';
  save.addEventListener('click', () => {
    const next = getSaved();
    const position = next.indexOf(text);
    if (position >= 0) next.splice(position, 1); else next.unshift(text);
    setStore('saved', next); renderSaved(); renderSentences();
  });
  line.append(num, copy, play, grammar, save);
  row.append(line);
  return row;
}
function renderLessons() {
  const container = $('#lesson-list');
  container.replaceChildren();
  $('#lesson-count').textContent = String(course.length) + ' 章';
  for (const lesson of course) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'lesson-button' + (lesson.id === activeLesson ? ' active' : '');
    button.setAttribute('aria-pressed', String(lesson.id === activeLesson));
    const name = document.createElement('span');
    name.className = 'lesson-name';
    name.textContent = lesson.title;
    const source = document.createElement('span');
    source.className = 'lesson-source';
    source.textContent = lesson.source + '　·　' + lesson.items.length + ' 句';
    button.append(name, source);
    button.addEventListener('click', () => {
      changeActiveLesson(lesson.id);
    });
    container.append(button);
  }
  const lesson = course.find(item => item.id === activeLesson) || course[0];
  $('#chapter-title').textContent = lesson.title;
  $('#chapter-source').textContent = lesson.source;
  $('#chapter-description').textContent = '点击文字听发音，▶ 读整句，文 查看语法。';
}
function renderSentences() {
  const list = $('#sentence-list');
  list.replaceChildren();
  const lesson = course.find(item => item.id === activeLesson) || course[0];
  const query = $('#search').value.trim().toLocaleLowerCase('de');
  const rows = lesson.items.filter(([text, zh]) => !query || (text + ' ' + zh).toLocaleLowerCase('de').includes(query));
  rows.forEach(([text, zh, , annotation], index) => list.append(sentenceRow(text, zh, index, annotation)));
  $('#result-count').textContent = rows.length + ' 句';
  if (!rows.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-message';
    empty.textContent = '没有找到匹配句子。';
    list.append(empty);
  }
}
function renderSaved() {
  const container = $('#saved-list');
  container.replaceChildren();
  const saved = getSaved();
  if (!saved.length) {
    const empty = document.createElement('div');
    empty.className = 'saved-empty';
    empty.textContent = '点星号收藏，稍后复习。';
    container.append(empty);
    return;
  }
  saved.slice(0, 7).forEach(text => {
    const line = document.createElement('div');
    line.className = 'saved-item';
    const open = document.createElement('button');
    open.type = 'button';
    open.textContent = text;
    open.title = text;
    open.addEventListener('click', () => speakTracked(text));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = '×';
    remove.title = '取消收藏';
    remove.setAttribute('aria-label', '取消收藏 ' + text);
    remove.addEventListener('click', () => {
      setStore('saved', getSaved().filter(value => value !== text));
      renderSaved();
      renderSentences();
    });
    line.append(open, remove);
    container.append(line);
  });
}
function renderQuiz(index) {
  const quizItem = quiz[index];
  if (!quizItem) return;
  const card = $('#quiz-card');
  card.replaceChildren();
  const number = document.createElement('div');
  number.className = 'quiz-progress';
  number.textContent = '练习 ' + (index + 1) + ' / ' + quiz.length;
  const prompt = document.createElement('h3');
  prompt.className = 'quiz-prompt';
  prompt.textContent = quizItem.prompt;
  const options = document.createElement('div');
  options.className = 'quiz-options';
  const result = document.createElement('div');
  result.className = 'quiz-result';
  result.setAttribute('aria-live', 'polite');
  const next = document.createElement('button');
  next.className = 'quiz-next';
  next.type = 'button';
  next.hidden = true;
  next.textContent = index + 1 < quiz.length ? '下一题 →' : '从头再练 →';
  next.addEventListener('click', () => renderQuiz((index + 1) % quiz.length));
  randomize(quizItem.options).forEach(option => {
    const answer = document.createElement('button');
    answer.type = 'button';
    answer.className = 'quiz-option';
    answer.textContent = option;
    answer.addEventListener('click', () => {
      options.querySelectorAll('button').forEach(button => { button.disabled = true; });
      if (option === quizItem.answer) {
        answer.classList.add('correct');
        result.textContent = '✓ 正确！' + quizItem.answer;
        markRead(quizItem.answer);
      } else {
        answer.classList.add('incorrect');
        result.textContent = '参考答案：' + quizItem.answer + '（已加入稍后复习）';
        const saved = getSaved(); if (!saved.includes(quizItem.answer)) saved.unshift(quizItem.answer);
        setStore('saved', saved); renderSaved();
      }
      next.hidden = false;
      const match = course.flatMap(item => item.items).find(item => item[0] === quizItem.answer);
      if (match) {
        const speak = document.createElement('button');
        speak.type = 'button';
        speak.className = 'quiz-next';
        speak.textContent = '🔊 听发音';
        speak.addEventListener('click', () => speakTracked(match[0]));
        options.append(speak);
      }
    });
    options.append(answer);
  });
  card.append(number, prompt, options, result, next);
}

function renderMap() {
  const lesson = course.find(item => item.id === activeLesson) || course[0];
  if (!lesson) return;
  const lessonPicker = $('#map-lesson');
  lessonPicker.replaceChildren();
  course.forEach(item => { const option = document.createElement('option'); option.value = item.id; option.textContent = item.title; lessonPicker.append(option); });
  lessonPicker.value = activeLesson;
  const picker = $('#map-sentence');
  const previous = picker.dataset.lesson === lesson.id ? picker.value : '';
  picker.dataset.lesson = lesson.id;
  picker.replaceChildren();
  lesson.items.forEach(([text, zh], index) => {
    const option = document.createElement('option');
    option.value = String(index); option.textContent = text + '　·　' + zh;
    picker.append(option);
  });
  picker.value = previous !== '' && lesson.items[Number(previous)] ? previous : '0';
  const [text, translation, , annotation] = lesson.items[Number(picker.value)] || lesson.items[0];
  const clauses = germanChunks(text, annotation);
  const parts = clauses[0]?.parts || [];
  const simple = clauses.length === 1 && parts.every(([de]) => germanTokens(de).length === 1) &&
    parts.some(([,role]) => role === '主语') && parts.some(([,role]) => /变位动词|谓语动词/.test(role)) && !/[,;0-9-]/.test(text);
  if (!simple) {
    const listen = document.createElement('button');
    listen.type = 'button';
    listen.className = 'map-listen';
    listen.textContent = '▶ ' + text;
    listen.onclick = () => speakTracked(text);
    $('#sentence-map').replaceChildren(listen, studyBlocks(clauses,'phrase',true));
    return;
  }
  const parsed = {labels: parts.map(([,role]) => role), rule: clauses[0].note};
  const map = $('#sentence-map'); map.replaceChildren();
  const words = text.match(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/gu) || [];
  const lower = words.map(word => word.toLocaleLowerCase('de'));
  const terminal = text.trim().match(/[.!?]+$/)?.[0] || '.';
  const whWords = new Set(['wer', 'was', 'wo', 'woher', 'wohin', 'wann', 'warum', 'wie', 'welche', 'welcher', 'welches']);
  const pronouns = new Set(['ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr']);
  const verbIndex = parsed.labels.findIndex(label => /谓语动词|动词/.test(label));
  const subjectIndex = parsed.labels.findIndex(label => label === '主语');
  const timeIndex = parsed.labels.findIndex(label => label === '时间');
  const questionIndex = whWords.has(lower[0]) ? 0 : -1;
  const verbIndices = parsed.labels.flatMap((label, index) => /谓语动词|动词/.test(label) ? [index] : []);
  const finiteClause = verbIndex >= 0 && subjectIndex >= 0 && words.length === parsed.labels.length;
  const rows = [];
  const baseSurface = text.trim().replace(/[.!?]+$/, '').match(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*|[,.!?;:]/gu) || [];
  let baseWordIndex = 0;
  const baseEntries = baseSurface.map(part => /[,.!?;:]/.test(part)
    ? { word: part, punctuation: true }
    : { word: part, role: parsed.labels[baseWordIndex++] || '其他成分' });
  const lowerMovedSubject = entries => entries.map((entry, index) => ({
    ...entry,
    word: index === 0 ? entry.word[0].toLocaleUpperCase('de') + entry.word.slice(1) : entry.role === '时间' ? entry.word.toLocaleLowerCase('de') : entry.role === '主语' && pronouns.has(entry.word.toLocaleLowerCase('de')) ? entry.word.toLocaleLowerCase('de') : entry.word
  }));
  const addRow = (title, subtitle, entries, ending = '.', note = '') => rows.push({ title, subtitle, entries, ending, note });

  const isQuestion = terminal === '?';
  const firstIsVerb = verbIndex === 0;
  const baseTitle = questionIndex >= 0 ? '特殊疑问句 / W-Question' : isQuestion && firstIsVerb ? '一般疑问句 / Yes/No Question' : verbIndex < 0 ? '固定表达 / Phrase' : '陈述句 / Statement';
  addRow(baseTitle, translation || '当前选中的句子', baseEntries, terminal);

  if (finiteClause) {
    if (questionIndex >= 0 || verbIndices.length > 1) {
      addRow('时间前置 / Inversion', '时间成分置于句首时，变位动词仍在第二位', [
        { word: '时间成分', role: '时间', placeholder: true },
        { word: words[verbIndex], role: '谓语动词' },
        { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
        { word: '其他成分…', role: '其他成分', placeholder: true }
      ], '.', '复合句含多个谓语，先用结构模板展示。');
    } else {
      const time = timeIndex >= 0 ? words[timeIndex] : 'Heute';
      const rest = words.map((_, index) => index).filter(index => index !== verbIndex && index !== subjectIndex && index !== timeIndex && index !== questionIndex);
      const ordered = [
        { word: time, role: '时间' },
        { word: words[verbIndex], role: '谓语动词' },
        { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
        ...rest.map(index => ({ word: words[index], role: parsed.labels[index] || '其他成分' }))
      ];
      const entries = lowerMovedSubject(ordered);
      const note = timeIndex < 0 ? '示例补入时间词 Heute，展示动词第二位与主语倒装。' : '把时间成分移到句首后，变位动词仍位于第二位。';
      addRow('时间前置 / Inversion', '时间放在句首，主语移到变位动词后', entries, '.', note);
    }

    if (questionIndex >= 0) {
      addRow('一般疑问句 / Yes/No Question', '变位动词 + 主语 + 其他成分', [
        { word: words[verbIndex], role: '谓语动词' },
        { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
        { word: '其他成分…', role: '其他成分', placeholder: true }
      ], '?', '这是一般疑问句的语序模板；具体内容依问题类型调整。');
    } else if (!isQuestion) {
      if (verbIndices.length > 1) {
        addRow('一般疑问句 / Yes/No Question', '变位动词 + 主语 + 其他成分', [
          { word: words[verbIndex], role: '谓语动词' },
          { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
          { word: '其他成分…', role: '其他成分', placeholder: true }
        ], '?', '复合句含多个谓语，显示基本问句结构。');
      } else {
        const rest = words.map((_, index) => index).filter(index => index !== verbIndex && index !== subjectIndex && index !== questionIndex);
        const entries = lowerMovedSubject([
          { word: words[verbIndex], role: '谓语动词' },
          { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
          ...rest.map(index => ({ word: words[index], role: parsed.labels[index] || '其他成分' }))
        ]);
        addRow('一般疑问句 / Yes/No Question', '变位动词放句首，主语紧跟其后', entries, '?');
      }
    }

    if (questionIndex >= 0) {
      addRow('特殊疑问句 / W-Question', '疑问词 + 变位动词 + 主语 + 其他成分', words.map((word, index) => ({ word, role: parsed.labels[index] || (index === 0 ? '疑问词' : '其他成分') })), '?', '当前句子已经是特殊疑问句。');
    } else if (verbIndices.length > 1) {
      addRow('特殊疑问句 / W-Question', '疑问词 + 变位动词 + 主语 + 其他成分', [
        { word: '疑问词', role: '疑问词', placeholder: true },
        { word: words[verbIndex], role: '谓语动词' },
        { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
        { word: '其他成分…', role: '其他成分', placeholder: true }
      ], '?', '复合句含多个谓语，先用结构模板展示。');
    } else {
      const ausIndex = lower.indexOf('aus');
      const locationIndex = lower.findIndex(word => ['in', 'im', 'am', 'auf'].includes(word));
      const states = new Set(['müde', 'glücklich', 'beschäftigt', 'kalt', 'jung']);
      const stateIndex = lower.findIndex(word => states.has(word));
      const objectWords = new Set(['deutsch', 'ki', 'ml', 'robotik', 'englisch', 'chinesisch', 'intelligenz', 'brot', 'lyoner', 'hunger', 'durst', 'zeit', 'unterricht']);
      const objectIndex = lower.findIndex((word, index) => index > verbIndex && objectWords.has(word));
      let questionWord = '';
      let remove = new Set([verbIndex, subjectIndex]);
      if (ausIndex >= 0) {
        questionWord = 'Woher'; remove.add(ausIndex); if (ausIndex + 1 < words.length) remove.add(ausIndex + 1);
      } else if (locationIndex >= 0) {
        questionWord = 'Wo'; remove.add(locationIndex); if (locationIndex + 1 < words.length) remove.add(locationIndex + 1);
      } else if (stateIndex >= 0) {
        questionWord = 'Warum';
      } else if (objectIndex >= 0 && !['bin', 'bist', 'ist', 'sind', 'seid'].includes(lower[verbIndex])) {
        questionWord = 'Was'; remove.add(objectIndex);
        if (objectIndex > 0 && lower[objectIndex - 1] === 'künstliche') remove.add(objectIndex - 1);
        for (let index = objectIndex + 1; index < lower.length; index++) {
          if (lower[index] === 'und' || objectWords.has(lower[index])) remove.add(index);
          else break;
        }
      }
      if (questionWord) {
        const indices = words.map((_, index) => index).filter(index => !remove.has(index));
        const entries = [
          { word: questionWord, role: '疑问词' },
          { word: words[verbIndex], role: '谓语动词' },
          { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
          ...indices.map(index => ({ word: words[index], role: parsed.labels[index] || '其他成分' }))
        ];
        addRow('特殊疑问句 / W-Question', '疑问词 + 变位动词 + 主语 + 其他成分', lowerMovedSubject(entries), '?');
      } else {
        addRow('特殊疑问句 / W-Question', '疑问词 + 变位动词 + 主语 + 其他成分', [
          { word: '疑问词', role: '疑问词', placeholder: true },
          { word: words[verbIndex], role: '谓语动词' },
          { word: words[subjectIndex].toLocaleLowerCase('de'), role: '主语' },
          { word: '其他成分…', role: '其他成分', placeholder: true }
        ], '?', '具体疑问词由想询问的信息决定；这里展示基本语序。');
      }
    }
  }

  const heading = document.createElement('div'); heading.className = 'map-current';
  const currentCopy = document.createElement('div');
  const currentTitle = document.createElement('strong'); currentTitle.textContent = '当前句子';
  const currentTranslation = document.createElement('span'); currentTranslation.textContent = translation || '点击下方词块可听发音';
  currentCopy.append(currentTitle, currentTranslation);
  const listen = document.createElement('button'); listen.type = 'button'; listen.className = 'map-listen'; listen.textContent = '▶ 整句';
  listen.setAttribute('aria-label', '朗读当前句子 ' + text); listen.addEventListener('click', () => speakTracked(text));
  heading.append(currentCopy, listen);
  const legend = document.createElement('div'); legend.className = 'map-legend';
  [['主语', 'subject'], ['变位动词', 'verb'], ['疑问词', 'question'], ['时间', 'time'], ['其他成分', 'other']].forEach(([label, kind]) => {
    const item = document.createElement('span'); item.className = 'map-legend-item';
    const swatch = document.createElement('i'); swatch.className = 'map-token map-token-' + kind; swatch.setAttribute('aria-hidden', 'true');
    const caption = document.createElement('span'); caption.textContent = label;
    item.append(swatch, caption); legend.append(item);
  });
  const board = document.createElement('div'); board.className = 'map-board';
  rows.forEach(row => {
    const block = document.createElement('article'); block.className = 'map-pattern';
    const subhead = document.createElement('div'); subhead.className = 'map-pattern-head';
    const title = document.createElement('h3'); title.textContent = row.title;
    const subtitle = document.createElement('span'); subtitle.textContent = row.subtitle;
    subhead.append(title, subtitle);
    const line = document.createElement('div'); line.className = 'map-token-line';
    row.entries.forEach(entry => {
      if (entry.punctuation) {
        const punctuation = document.createElement('span'); punctuation.className = 'map-punctuation'; punctuation.textContent = entry.word; line.append(punctuation); return;
      }
      const kind = /主语/.test(entry.role) ? 'subject' : /谓语动词/.test(entry.role) ? 'verb' : /疑问词/.test(entry.role) ? 'question' : /时间/.test(entry.role) ? 'time' : 'other';
      if (entry.placeholder) {
        const token = document.createElement('span'); token.className = 'map-token map-token-' + kind + ' map-token-placeholder'; token.textContent = entry.word; line.append(token);
      } else {
        const token = document.createElement('button'); token.type = 'button'; token.lang = 'de'; token.className = 'map-token map-token-' + kind;
        token.textContent = entry.word; token.title = entry.role + ' · 点读 ' + entry.word; token.setAttribute('aria-label', entry.role + '，朗读 ' + entry.word);
        token.addEventListener('click', () => speakTracked(entry.word)); line.append(token);
      }
    });
    const punctuation = document.createElement('span'); punctuation.className = 'map-punctuation'; punctuation.textContent = row.ending; line.append(punctuation);
    block.append(subhead, line);
    if (row.note) { const note = document.createElement('p'); note.className = 'map-pattern-note'; note.textContent = row.note; block.append(note); }
    board.append(block);
  });
  const rule = document.createElement('p'); rule.className = 'map-rule'; rule.textContent = parsed.rule;
  map.append(heading, legend, board, rule);
}
let recallIndex = 0;
let pendingImport = null;
function renderRecall() {
  const lesson = course.find(item => item.id === activeLesson) || course[0];
  if (!lesson) return;
  recallIndex = Math.min(recallIndex, lesson.items.length - 1);
  const lessonPicker = $('#recall-lesson');
  lessonPicker.replaceChildren();
  course.forEach(item => { const option = document.createElement('option'); option.value = item.id; option.textContent = item.title; lessonPicker.append(option); });
  lessonPicker.value = activeLesson;
  const [text, translation] = lesson.items[recallIndex];
  const card = $('#recall-card'); card.replaceChildren();
  const progressLine = document.createElement('div'); progressLine.className = 'quiz-progress';
  progressLine.textContent = lesson.title + ' · 回忆 ' + (recallIndex + 1) + ' / ' + lesson.items.length;
  const prompt = document.createElement('h3'); prompt.className = 'recall-prompt'; prompt.textContent = translation;
  const reveal = document.createElement('button'); reveal.type = 'button'; reveal.className = 'recall-reveal';
  reveal.textContent = '显示德语答案';
  const answer = document.createElement('div'); answer.className = 'recall-answer'; answer.hidden = true;
  const german = document.createElement('strong'); german.lang = 'de'; german.textContent = text;
  const listen = document.createElement('button'); listen.type = 'button'; listen.className = 'recall-listen'; listen.textContent = '▶ 听发音';
  listen.addEventListener('click', () => speakTracked(text)); answer.append(german, listen);
  reveal.addEventListener('click', () => { answer.hidden = false; reveal.hidden = true; });
  const actions = document.createElement('div'); actions.className = 'recall-actions';
  const remembered = document.createElement('button'); remembered.type = 'button'; remembered.className = 'recall-known'; remembered.textContent = '✓ 记住了';
  remembered.addEventListener('click', () => { markRead(text); recallIndex = (recallIndex + 1) % lesson.items.length; renderRecall(); });
  const review = document.createElement('button'); review.type = 'button'; review.className = 'recall-review'; review.textContent = '↻ 加入稍后复习';
  review.addEventListener('click', () => {
    const saved = getSaved(); if (!saved.includes(text)) saved.unshift(text);
    setStore('saved', saved); renderSaved(); recallIndex = (recallIndex + 1) % lesson.items.length; renderRecall();
  });
  actions.append(remembered, review); card.append(progressLine, prompt, reveal, answer, actions);
}
function cleanMarkdown(value) {
  return value
    .replace(/!?\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\*\*|__|~~|`/g, '')
    .replace(/\\([\\`*_{}\[\]()#+.!>])/g, '$1')
    .trim();
}
function parseMarkdown(source, fileName = '我的 Markdown') {
  const titleFromFile = fileName.replace(/\.(md|markdown|txt)$/i, '').trim() || '我的 Markdown';
  const groups = [{ title: titleFromFile, source: '自定义材料', items: [] }];
  let current = groups[0];
  let inFence = false;
  let tableColumns = { de: 0, zh: 1, parts: -1, rule: -1 };
  const seenPairs = new Set();
  const pushPair = (rawGerman, rawChinese = '', annotation = null) => {
    const german = cleanMarkdown(rawGerman);
    const chinese = cleanMarkdown(rawChinese);
    if (!german || german.length > 220 || /^(deutsch|german|德语|中文|chinesisch)$/i.test(german)) return;
    if (chinese && !/[\p{Script=Han}]/u.test(chinese)) return;
    if (!chinese && !/[.!?]$/.test(german)) return;
    const key = german.toLocaleLowerCase('de') + '\u0000' + chinese;
    if (seenPairs.has(key)) return;
    seenPairs.add(key);
    const tokenCount = german.match(/[\p{L}\p{M}]+/gu)?.length || 0;
    current.items.push([german, chinese, tokenCount <= 3 && !/[.!?]$/.test(german) ? 'vocabulary' : 'sentence', annotation]);
  };
  for (const rawLine of source.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (/^```|^~~~/.test(trimmed)) { inFence = !inFence; continue; }
    if (inFence || !trimmed || /^---+$/.test(trimmed) || /^<!--/.test(trimmed) || /^\|?\s*:?-{2,}/.test(trimmed)) continue;
    const heading = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const headingTitle = cleanMarkdown(heading[2]);
      if (groups.length === 1 && current.items.length === 0 && current.title === titleFromFile) current.title = headingTitle;
      else {
        current = { title: headingTitle, source: '自定义材料', items: [] };
        groups.push(current);
      }
      continue;
    }
    let line = trimmed.replace(/^>\s?/, '').replace(/^[-*+]\s+/, '').replace(/^\d+[.)]\s+/, '');
    if (line.startsWith('|') && line.endsWith('|')) {
      const cells = line.slice(1, -1).split('|').map(cell => cleanMarkdown(cell));
      const headers = cells.map(cell => cell.toLocaleLowerCase());
      const deIndex = headers.findIndex(cell => /^(deutsch|german|德语|句子)$/.test(cell));
      const zhIndex = headers.findIndex(cell => /^(中文|汉语|chinesisch|chinese|translation|翻译)$/.test(cell));
      if (deIndex >= 0 && zhIndex >= 0) {
        tableColumns = {
          de: deIndex,
          zh: zhIndex,
          parts: headers.findIndex(cell => /^(词语标注|标注|成分|词语功能|parts|annotations)$/.test(cell)),
          rule: headers.findIndex(cell => /^(语法提示|规则|rule|grammar)$/.test(cell))
        };
        continue;
      }
      if (cells.length >= 2 && cells[tableColumns.de] && cells[tableColumns.zh]) {
        const parts = tableColumns.parts >= 0 ? cells[tableColumns.parts].split(/[;；]/).map(value => {
          const match = value.trim().match(/^(.+?)\s*=\s*(.+)$/);
          return match ? { text: cleanMarkdown(match[1]), role: cleanMarkdown(match[2]) } : null;
        }).filter(Boolean) : [];
        const rule = tableColumns.rule >= 0 ? cells[tableColumns.rule] : '';
        const annotation = parts.length || rule ? { parts, rule } : null;
        pushPair(cells[tableColumns.de], cells[tableColumns.zh], annotation);
      }
      continue;
    }
    const pair = line.match(/^(.+?)\s*(?:—|–|->|=>|\|)\s*(.+)$/);
    if (pair) { pushPair(pair[1], pair[2]); continue; }
    const colonPair = line.match(/^([\p{L}\p{M}][^:：]{0,100})[:：]\s*([\p{Script=Han}].+)$/u);
    if (colonPair) { pushPair(colonPair[1], colonPair[2]); continue; }
    const cjkPair = line.match(/^(.+?\S)\s{2,}([\p{Script=Han}].+)$/u);
    if (cjkPair) { pushPair(cjkPair[1], cjkPair[2]); continue; }
    const sentence = cleanMarkdown(line);
    if (/^[\p{Lu}][\p{L}\p{M}\p{N}\s,'’().!?-]{1,220}[.!?]$/u.test(sentence) && !/[\p{Script=Han}]/u.test(sentence)) pushPair(sentence);
  }
  return groups.filter(group => group.items.length);
}
const annotationTitleMap = new Map([
  ['lesson 1-8|打招呼与自我介绍', 'intro'],
  ['lesson 9-11|动词变位', 'verbs'],
  ['lesson 9-11|语序与提问', 'word-order'],
  ['lesson 12-15|sein 与 haben', 'sein-haben'],
  ['lesson 16-18|年龄与日常对话', 'daily-life']
]);
function normalizedAnnotationTitle(title) {
  return title.trim().replace(/[–—]/g, '-').replace(/\s*·\s*/g, '|').replace(/\s+/g, ' ').toLocaleLowerCase();
}
function parsePlainImport(source, type, title) {
  let lines = source.replace(/\\\s*\r?\n/g, '\n').split(/\r?\n/).map(line => line.trim().replace(/\\+$/, '').trim()).filter(Boolean);
  if (type === 'sentences') lines = lines.flatMap(sentencesOf);
  const turns = [];
  const explicitCount = lines.filter(line => /^([^:：]{1,40})[:：](?!\d)\s*(.+)$/u.test(line)).length;
  if (type === 'duo' && explicitCount > 0 && explicitCount !== lines.length) throw new Error('角色名标记不完整，请给每行补上角色名，或全部去掉按 A / B 交替。');
  const items = [];
  const names = new Set();
  for (const [index, line] of lines.entries()) {
    const marked = type === 'sentences' ? null : line.match(/^([^:：]{1,40})[:：](?!\d)\s*(.+)$/u);
    if (type === 'multi' && !marked) throw new Error('多人对话请为每一轮发言加角色名，例如 Max: Hallo!；未标记的内容不会自动猜测角色。');
    const speaker = marked ? marked[1].trim() : index % 2 === 0 ? '角色 A' : '角色 B';
    const text = (marked ? marked[2] : line).trim();
    if (type !== 'sentences') { names.add(speaker); turns.push({ speaker, text }); }
    items.push([text, '', 'sentence', null]);
  }
  if (!items.length) return [];
  if (type === 'duo' && names.size > 2) throw new Error('识别到超过两个角色，请改选“多人对话”。');
  return [{ title: title.trim() || (type === 'sentences' ? '我的句子' : '我的对话'), source: type === 'sentences' ? '句子导入' : '对话导入', items, ...(type !== 'sentences' ? { turns } : {}) }];
}
function renderDialogue() {
  const picker = $('#dialogue-course');
  const previous = picker.value;
  const dialogues = course.filter(item => Array.isArray(item.turns) && item.turns.length);
  picker.replaceChildren();
  dialogues.forEach(item => picker.add(new Option(item.title, item.id)));
  picker.value = dialogues.some(item => item.id === previous) ? previous : dialogues[0]?.id || '';
  const lesson = dialogues.find(item => item.id === picker.value);
  const rolePicker = $('#dialogue-role');
  const previousRole = rolePicker.value;
  rolePicker.replaceChildren(new Option('全部台词 · 听读模式', ''));
  const container = $('#dialogue-lines'); container.replaceChildren();
  if (!lesson) {
    const empty = document.createElement('p'); empty.textContent = '还没有对话。去“导入资料”，选择双人或多人对话。'; container.append(empty); return;
  }
  [...new Set(lesson.turns.map(turn => turn.speaker))].forEach(name => rolePicker.add(new Option(name, name)));
  rolePicker.value = [...rolePicker.options].some(option => option.value === previousRole) ? previousRole : '';
  const names = [...new Set(lesson.turns.map(turn => turn.speaker))];
  lesson.turns.forEach((turn, index) => {
    const own = rolePicker.value === turn.speaker;
    const card = document.createElement('article'); card.className = 'dialogue-turn' + (names.indexOf(turn.speaker) % 2 ? ' dialogue-alternate' : '');
    const label = document.createElement('strong'); label.textContent = (index + 1) + ' · ' + turn.speaker + (own ? ' · 轮到你' : '');
    const row = sentenceRow(turn.text, lesson.items[index]?.[1] || '', index, lesson.items[index]?.[3], container.dataset.mode);
    row.hidden = own;
    const reveal = document.createElement('button'); reveal.type = 'button'; reveal.className = 'recall-reveal'; reveal.textContent = '揭晓台词，开始跟读'; reveal.hidden = !own;
    reveal.addEventListener('click', () => { row.hidden = false; reveal.hidden = true; });
    card.append(label, reveal, row); container.append(card);
  });
}
$('#dialogue-course').addEventListener('change', () => { $('#dialogue-role').value = ''; renderDialogue(); });
$('#dialogue-role').addEventListener('change', renderDialogue);
$('#import-type').addEventListener('change', () => {
  updateImportSize();
  const type = $('#import-type').value;
  document.querySelector('.annotation-format').hidden = type !== 'markdown';
  $('#markdown-input').placeholder = {sentences:'Heute ist Montag. Wir fahren mit dem Bus zur Schule.',duo:'Hallo! Wie geht’s dir?\nDanke, gut!',multi:'Max: Hallo!\nAnna: Guten Morgen!\nJan: Hallo zusammen!',markdown:'# Kapitel 1\n- Guten Morgen! — 早上好！'}[type];
  const hints = { markdown: '读取 Markdown 标题、双语表格和语法标注。', sentences: '粘贴德语段落，自动分句。', duo: '每行是一轮发言，无角色名时按 A / B 交替。也支持 Max: Hallo!。请在预览里核对角色。', multi: '每行是一轮发言，请用角色名标记，例如 Max: Hallo!。同一行可包含多个句子。' };
  $('#import-type-hint').textContent = hints[$('#import-type').value];
});
$('#import-title').addEventListener('input', updateImportSize);
function renderImportPreview(groups) {
  const preview = $('#import-preview'); preview.replaceChildren();
  const total = groups.reduce((sum, group) => sum + group.items.length, 0);
  const heading = document.createElement('strong'); heading.textContent = '提取到 ' + groups.length + ' 个章节、' + total + ' 条词句';
  const list = document.createElement('ul');
  groups.forEach(group => {
    const item = document.createElement('li');
    const sample = group.items[0][0];
    item.textContent = group.title + ' · ' + group.items.length + (group.turns ? ' 轮' : ' 条');
    item.append(studyBlocks(germanChunks(sample),'phrase'));
    list.append(item);
  });
  preview.append(heading, list);
  groups.filter(group => group.turns).forEach(group => {
    group.turns.forEach(turn => { const line = document.createElement('p'); line.textContent = turn.speaker + '：' + turn.text; preview.append(line); });
  });
  preview.hidden = false;
}
function updateImportSize() {
  const length = $('#markdown-input').value.length;
  $('#import-size').textContent = length.toLocaleString() + ' 字符';
  if (pendingImport) { pendingImport = null; $('#import-preview').hidden = true; $('#add-imported-course').hidden = true; }
}
$('#markdown-file').addEventListener('change', async event => {
  const file = event.currentTarget.files?.[0];
  if (!file) return;
  if (file.size > 1024 * 1024) { $('#import-status').textContent = '文件大于 1 MB。请先拆分材料，避免一次导入过多内容。'; return; }
  try {
    if (/\.(md|markdown)$/i.test(file.name)) {
      $('#import-type').value = 'markdown';
      $('#import-type').dispatchEvent(new Event('change'));
    }
    $('#markdown-input').value = await file.text();
    $('#import-status').textContent = '已读取 ' + file.name + '，内容仍保留在本机。';
    updateImportSize();
  } catch { $('#import-status').textContent = '文件无法读取，请另存为 UTF-8 的 Markdown 或纯文本。'; }
});
$('#markdown-input').addEventListener('input', updateImportSize);
$('#analyze-markdown').addEventListener('click', () => {
  const input = $('#markdown-input').value;
  if (!input.trim()) { $('#import-status').textContent = '请先选择 Markdown 文件或粘贴内容。'; return; }
  if (input.length > 200000) { $('#import-status').textContent = '内容超过 20 万字符。请拆分后再导入。'; return; }
  try {
    pendingImport = $('#import-type').value === 'markdown' ? parseMarkdown(input, $('#markdown-file').files?.[0]?.name || '我的 Markdown') : parsePlainImport(input, $('#import-type').value, $('#import-title').value);
  } catch (error) { $('#import-status').textContent = error.message; pendingImport = null; $('#import-preview').hidden = true; $('#add-imported-course').hidden = true; return; }
  if (!pendingImport.length) {
    $('#import-status').textContent = '没有识别到可学习的词句。请用标题分章，并用“德语 — 中文”或双语表格整理。';
    $('#import-preview').hidden = true; $('#add-imported-course').hidden = true; return;
  }
  renderImportPreview(pendingImport);
  $('#import-status').textContent = '提取在本机完成，没有调用模型或上传文本。';
  $('#add-imported-course').hidden = false;
});
$('#clear-markdown').addEventListener('click', () => {
  $('#markdown-input').value = ''; $('#markdown-file').value = ''; pendingImport = null;
  $('#import-preview').hidden = true; $('#add-imported-course').hidden = true; $('#import-status').textContent = '';
  updateImportSize();
});
$('#add-imported-course').addEventListener('click', () => {
  if (!pendingImport?.length) return;
  const imported = getStore('imports', []);
  const safeImports = Array.isArray(imported) ? imported.filter(item => item && typeof item.id === 'string' && Array.isArray(item.items)) : [];
  let annotatedCount = 0;
  let matchedBoards = [];
  let recognizedBoard = false;
  const savedAnnotations = getStore('annotations', {});
  const annotationOverrides = savedAnnotations && typeof savedAnnotations === 'object' && !Array.isArray(savedAnnotations) ? savedAnnotations : {};
  for (const group of pendingImport) {
    const boardId = annotationTitleMap.get(normalizedAnnotationTitle(group.title));
    if (!boardId) continue;
    const board = course.find(item => item.id === boardId);
    if (!board) continue;
    if (!group.items.some(item => item[3]?.parts?.length)) continue;
    recognizedBoard = true;
    const sentenceAnnotations = { ...(annotationOverrides[boardId] || {}) };
    let matched = 0;
    group.items.forEach(([text, translation, , annotation]) => {
      if (!annotation || !Array.isArray(annotation.parts) || !annotation.parts.length) return;
      const index = board.items.findIndex(item => item[0] === text);
      if (index < 0) return;
      sentenceAnnotations[text] = annotation;
      matched++;
    });
    if (matched) {
      annotationOverrides[boardId] = sentenceAnnotations;
      annotatedCount += matched;
      matchedBoards.push(board.title);
    }
  }
  if (matchedBoards.length) {
    if (!setStore('annotations', annotationOverrides)) {
      $('#import-status').textContent = '本机存储空间不足，标注未能保存。现有课程未改动。';
      return;
    }
    course.forEach(lesson => {
      const byText = annotationOverrides[lesson.id];
      if (!byText) return;
      lesson.items = lesson.items.map(item => byText[item[0]] ? [item[0],item[1],item[2],byText[item[0]]] : item);
    });
    activeLesson = course.find(item => item.title === matchedBoards[0])?.id || activeLesson;
    renderLessons(); renderSentences(); renderSaved(); renderMap(); renderRecall();
      $('#import-status').textContent = '已按标题和句子全文精确匹配到「' + matchedBoards.join('、') + '」，更新 ' + annotatedCount + ' 句标注；其他板块未改动。';
    $('#add-imported-course').hidden = true;
    activateView('library');
    return;
  }
  if (recognizedBoard) {
    $('#import-status').textContent = '文件标题匹配到课程板块，但没有句子全文完全一致的条目。为避免错配，没有导入或改动任何板块。';
    return;
  }
  const timestamp = Date.now() + '-' + Math.random().toString(36).slice(2, 8);
  const fresh = pendingImport.map((group, index) => ({ ...group, id: 'custom-' + timestamp + '-' + index }));
  if (!setStore('imports', [...safeImports, ...fresh])) {
    $('#import-status').textContent = '本机存储空间不足，未能保存课程。请删除部分旧课程或导入较小的文件。';
    return;
  }
  course.push(...fresh); activeLesson = fresh[0].id; recallIndex = 0;
  renderLessons(); renderSentences(); renderSaved(); renderMap(); renderRecall();
  $('#import-status').textContent = '已加入课程。你可以从“学习材料”开始点读，也可以打开句子结构和回忆练习。';
  $('#add-imported-course').hidden = true;
  activateView(fresh[0].turns ? 'dialogue' : 'library');
  if (fresh[0].turns) { $('#dialogue-course').value = fresh[0].id; renderDialogue(); }
});
function changeActiveLesson(id) {
  if (!course.some(item => item.id === id)) return;
  activeLesson = id;
  recallIndex = 0;
  $('#search').value = '';
  renderLessons(); renderSentences(); renderMap(); renderRecall();
}
$('#map-sentence').addEventListener('change', renderMap);
$('#map-lesson').addEventListener('change', event => changeActiveLesson(event.currentTarget.value));
$('#recall-lesson').addEventListener('change', event => changeActiveLesson(event.currentTarget.value));
function activateView(view) {
  if (!['library', 'practice', 'map', 'recall', 'import', 'dialogue'].includes(view)) return;
  document.querySelectorAll('.tab').forEach(tab => {
    const active = tab.dataset.view === view;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  });
  $('#library-view').hidden = view !== 'library';
  $('#practice-view').hidden = view !== 'practice';
  $('#map-view').hidden = view !== 'map';
  $('#recall-view').hidden = view !== 'recall';
  $('#import-view').hidden = view !== 'import';
  $('#dialogue-view').hidden = view !== 'dialogue';
  if (view === 'dialogue') renderDialogue();
  if (view === 'map') renderMap();
  if (view === 'recall') renderRecall();
}
document.querySelector('.tabs').addEventListener('click', event => {
  const button = event.target.closest('[data-view]');
  if (button) activateView(button.dataset.view);
});
document.querySelector('.tabs').addEventListener('keydown', event => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
  const tabs = [...document.querySelectorAll('.tab[role="tab"]')];
  const index = tabs.indexOf(document.activeElement);
  if (index < 0) return;
  event.preventDefault();
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
  tabs[next].focus();
  activateView(tabs[next].dataset.view);
});
$('#toggle-translation').addEventListener('click', event => {
  showTranslation = !showTranslation;
  event.currentTarget.innerHTML = (showTranslation ? '中译已显示' : '中译已隐藏') + ' <span>⌄</span>';
  event.currentTarget.setAttribute('aria-pressed', String(showTranslation));
  renderSentences();
});
$('#search').addEventListener('input', renderSentences);
document.addEventListener('keydown', event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    $('#search').focus();
  }
  if (event.key === 'Escape' && settings.open) settings.close();
});
$('#speed').addEventListener('input', () => {
  const value = Number($('#speed').value).toFixed(1) + '×';
  $('#speed-value').value = value;
  if (player) player.playbackRate = Number($('#speed').value);
});
$('#voice-select').addEventListener('change', event => {
  stopPlayback();
  if (speechWorker) { speechWorker.terminate(); speechWorker = null; }
  pending.forEach(job => job.reject(new Error('音色已切换'))); pending.clear(); generated.clear();
  setStore('voice', event.currentTarget.value);
  $('#voice-note').textContent = event.currentTarget.value === 'piper'
    ? 'Piper Thorsten 使用本地中等品质模型；准备离线包后可断网朗读。'
    : event.currentTarget.value.startsWith('system:') ? '使用设备本地音色。' : '首次朗读需联网下载所选音色；文本在本设备处理。高品质需要更多内存。';
});
$('#theme-toggle').addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
applyTheme(document.documentElement.dataset.theme, false);
refreshVoiceOptions();
if ('speechSynthesis' in window) window.speechSynthesis.addEventListener('voiceschanged', refreshVoiceOptions);
$('#clear-saved').addEventListener('click', () => {
  setStore('saved', []);
  renderSaved();
  renderSentences();
});
$('#open-settings').addEventListener('click', () => settings.showModal());
$('#open-settings-small').addEventListener('click', () => settings.showModal());
document.addEventListener('selectionchange', () => {
  const selected = window.getSelection()?.toString().trim() || '';
  $('#selection-text').textContent = selected;
  $('#selection-bar').hidden = !(selected.length > 1 && selected.length <= 2000);
});
$('#read-selection').addEventListener('click', () => speakTracked($('#selection-text').textContent));
$('#copy-selection').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('#selection-text').textContent); }
  catch { $('#status').textContent = '复制不可用，请使用键盘快捷键。'; }
});
document.addEventListener('pointerup', event => {
  if (event.target.closest('button, input, dialog')) return;
  setTimeout(() => {
    const text = window.getSelection()?.toString().trim() || '';
    if (text.length > 1 && text.length <= 2000) {
      $('#selection-text').textContent = text;
      $('#selection-bar').hidden = false;
    }
  }, 0);
});
function loadSeen() {
  const data = getStore('seen', { date: sampleDate(), texts: [] });
  if (data.date === sampleDate()) data.texts.forEach(text => seen.add(text));
  flash();
}
function setOfflineState(text) {
  $('#offline-state').textContent = text;
  progress.textContent = text;
}
async function configureOffline() {
  if (!('serviceWorker' in navigator) || !isSecureContext) {
    setOfflineState('离线资源需要 localhost 或 HTTPS。');
    $('#download').disabled = $('#clear-cache').disabled = $('#download-dialog').disabled = true;
    return;
  }
  const registration = await navigator.serviceWorker.register('./sw.js');
  const ready = await navigator.serviceWorker.ready;
  function send(type, voice) {
    return new Promise((resolve, reject) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = ({ data }) => {
        if (data.state === 'progress') {
          setOfflineState('正在准备离线包 ' + data.done + ' / ' + data.total);
        } else {
          channel.port1.close();
          if (data.state === 'error') reject(new Error(data.message));
          else resolve(data.state);
        }
      };
      (registration.active || ready.active).postMessage({ type, voice }, [channel.port2]);
    });
  }
  const update = state => setOfflineState(state === 'ready' ? '已下载，可断网学习。' : '尚未下载离线包。');
  update(await send('status'));
  async function download() {
    $('#download').disabled = $('#download-dialog').disabled = $('#clear-cache').disabled = true;
    try {
      if (navigator.storage?.persist) await navigator.storage.persist().catch(() => false);
      update(await send('download'));
      $('#status').textContent = '离线语音已准备好。';
    } catch (error) {
      setOfflineState('下载未完成，请检查网络和存储空间。');
      progress.textContent += ' ' + error.message;
    } finally { $('#download').disabled = $('#download-dialog').disabled = $('#clear-cache').disabled = false; }
  }
  for (const [id, voice] of [['download-voice', null], ['download-voices', 'all']]) {
    $(id).addEventListener('click', async () => {
      const chosen = voice || $('#voice-select').value;
      if (chosen.startsWith('system:')) { setOfflineState('系统音色由设备管理，无需下载。'); return; }
      $(id).disabled = true;
      try { await send('voices', chosen); setOfflineState('音色下载完成，可离线使用。'); } catch (error) { setOfflineState(error.message); } finally { $(id).disabled = false; }
    });
  }
  $('#download').addEventListener('click', download);
  $('#download-dialog').addEventListener('click', download);
  $('#clear-cache').addEventListener('click', async () => {
    try { update(await send('clear')); }
    catch (error) { setOfflineState(error.message); }
  });
}
fetch('./lessons.json').then(response => {
  if (!response.ok) throw new Error('material');
  return response.json();
}).then(data => {
  const imported = getStore('imports', []);
  const storedAnnotations = getStore('annotations', {});
  const savedAnnotations = storedAnnotations && typeof storedAnnotations === 'object' && !Array.isArray(storedAnnotations) ? storedAnnotations : {};
  return {data, imported, overrides:savedAnnotations};
}).then(({ data, imported, overrides }) => {
  course = data.lessons.map(lesson => {
    if (lesson.speakers) lesson.turns = lesson.items.map(([text],i) => ({text,speaker:lesson.speakers[i]}));
    const byText = overrides[lesson.id] || {};
    if (!Object.keys(byText).length) return lesson;
    return { ...lesson, items: lesson.items.map(item => byText[item[0]] ? [item[0],item[1],item[2],byText[item[0]]] : item) };
  }).concat(Array.isArray(imported) ? imported.filter(item => item && typeof item.id === 'string' && typeof item.title === 'string' && Array.isArray(item.items)) : []);
  quiz = data.quiz;
  activeLesson = course[0].id;
  renderLessons();
  renderSentences();
  renderSaved();
  renderQuiz(0);
  renderMap();
  renderRecall();
  loadSeen();
}).catch(() => {
  $('#chapter-title').textContent = '学习材料暂不可用';
  $('#chapter-description').textContent = '重新加载页面试试。';
});
configureOffline().catch(() => setOfflineState('离线功能初始化失败，请重新加载页面。'));

$('#read-all').addEventListener('click', async () => {
  const batch = ++readingBatch;
  const lesson = course.find(item => item.id === activeLesson);
  if (!lesson) return;
  const query = $('#search').value.trim().toLocaleLowerCase('de');
  const rows = lesson.items.filter(([de, zh]) => !query || (de + ' ' + zh).toLocaleLowerCase('de').includes(query));
  for (const [text] of rows) {
    if (batch !== readingBatch) break;
    await speakTrackedAsync(text);
  }
});
async function speakTrackedAsync(text) { markRead(text); await speak(text); }
$('#stop-all').addEventListener('click', () => { readingBatch++; stopPlayback(); });
