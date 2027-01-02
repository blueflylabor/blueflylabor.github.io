// UI labels only: German learning material and translations remain intact.
(() => {
  const pairs = {
    '点读单位':'Listen by','词':'Word','短语':'Phrase','分句':'Clause','导入文本或对话':'Import text or dialogue',
    '德语段落 · 自动分句':'German text · auto split','Markdown · 可选标注':'Markdown · optional notes',
    '粘贴德语段落，自动分句。':'Paste a German paragraph to split it into sentences.',
    '点击文字听发音，▶ 读整句，文 查看语法。':'Tap to listen. Use ▶ for the sentence or 文 for grammar.',
    '德语':'German', '练习室':'Practice room', '语音在本机运行':'Local speech',
    '读一句，听一句。':'Read. Listen. Repeat.', '把课上练过的德语，变成可以点读和跟读的材料。':'Turn your German notes into listening and speaking practice.',
    '个人学习档案':'Learning profile', '📖 学习材料':'📖 Materials', '✦ 句型练习':'✦ Quiz', '🧠 句子结构':'🧠 Sentence structure', '↻ 回忆练习':'↻ Recall', '＋ 导入资料':'+ Import', '🎭 对话跟读':'🎭 Dialogue',
    '离线语音':'Offline speech', '课程目录':'Lessons', '学习材料':'Materials', '点单词听词音 · 点句子听整句':'Click a word or sentence to listen',
    '▶ 朗读全部':'▶ Read all', '■ 停止':'■ Stop', '中译已显示':'Hide translation', '中译已隐藏':'Show translation',
    '今日学习':'Today', '收藏句子':'Saved sentences', '清空':'Clear', '设备语音':'Speech', '本地':'Local', '清除下载':'Clear downloads',
    '学习与声音':'Appearance & speech', '德语音色与品质':'German voice & quality', '朗读速度':'Speech rate', '离线语音资源':'Offline resources',
    '下载当前音色':'Download selected voice', '下载全部音色':'Download all voices', '下载离线包':'Download offline pack', '语音模型来源与许可':'Voice sources & licenses',
    '导入类型':'Import type', '材料名称':'Material title', '选择文本或 Markdown 文件':'Choose text or Markdown', '或粘贴文本':'Or paste your text here',
    '带标注 Markdown':'Annotated Markdown', '普通句子 · 每行一句':'Sentences · one per line', '双人对话 · 自动交替':'Two speakers · alternating turns', '多人对话 · 角色名标记':'Multiple speakers · named turns',
    '提取学习内容':'Preview import', '加入课程并开始学习':'Save and start learning', '选择对话':'Choose dialogue', '我练习的角色':'My role',
    '全部台词 · 听读模式':'All roles · listening mode', '揭晓台词，开始跟读':'Reveal and repeat', '选择章节':'Choose lesson', '选择当前章节的句子':'Choose sentence',
    '显示德语答案':'Reveal German answer', '▶ 听发音':'▶ Listen', '点读即可开始':'Click to listen', '播放完成':'Playback complete',
    '查看带标注材料格式':'Annotated text format', '朗读选中文本':'Read selection', '复制':'Copy', '声音在本机生成或播放':'Speech runs on this device',
    '声音在本设备生成，文本不上传。':'Speech runs locally. Text stays on your device.'
  };
  let language; try { language = localStorage.getItem('german-lab-language') || 'zh'; } catch { language = 'zh'; }
  const originals = new WeakMap();
  function update() {
    document.documentElement.lang = language === 'en' ? 'en' : 'zh-CN';
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      if (node.parentElement.closest('script,style,.german-text,.translation-text,.grammar-analysis,.sentence-map,.lesson-list,#markdown-input,#import-preview,#chapter-title,#chapter-source,.dialogue-turn')) continue;
      if (!originals.has(node)) originals.set(node, node.textContent);
      const original = originals.get(node); const key = original.trim();
      if (pairs[key]) { const value = language === 'en' ? original.replace(key, pairs[key]) : original; if (node.textContent !== value) node.textContent = value; }
    }
    const button = document.getElementById('language-toggle'); if (button.textContent !== (language === 'en' ? '中文' : 'EN')) button.textContent = language === 'en' ? '中文' : 'EN';
  }
  document.getElementById('language-toggle').addEventListener('click', () => { language = language === 'en' ? 'zh' : 'en'; try { localStorage.setItem('german-lab-language', language); } catch {} update(); });
  let scheduled = false;
  new MutationObserver(() => { if (!scheduled) { scheduled = true; requestAnimationFrame(() => { scheduled = false; update(); }); } }).observe(document.body, { childList: true, subtree: true });
  update();
})();
