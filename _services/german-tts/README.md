# 德语自然语音代理

网站默认使用浏览器语音。需要 ElevenLabs 时，可自行部署 worker.js 到 Cloudflare Workers。

1. 在 ElevenLabs 选择标准德语声音，记录 Voice ID，创建 API key。确认所选模型和账户有使用权限。
2. 在 Cloudflare Workers 创建 Worker，将 worker.js 作为模块入口部署。配置变量：
   - ALLOWED_ORIGIN：网站的完整来源，如 https://blueflylabor.github.io（不含路径和末尾斜杠）。
   - VOICE_ID：德语声音 ID。
   - MODEL_ID：可选，默认 eleven_v4；也可设为 eleven_multilingual_v2。
   - ELEVENLABS_API_KEY：使用 Worker Secret 存储 API key。
   - ACCESS_TOKEN：使用 Worker Secret 存储随机生成的长令牌，仅供本人使用。
3. 在德语页面展开「朗读声音设置」，选择 ElevenLabs，填入 Worker HTTPS 地址和访问令牌。

令牌只保留在当前页面内存中。不要把 API key 或令牌提交到仓库。代理只允许配置的来源和令牌；浏览器来源限制不能代替身份验证。若要向公众开放，需先实现用户登录、服务端配额和速率限制，并设置供应商费用上限。文本会发送给 ElevenLabs，生成可能计费。页面内缓存最近生成的音频，刷新后清除。

默认浏览器语音取决于系统安装的德语声音。整句按钮可朗读当前行；全文朗读在代理模式下限 2000 字符，可分句使用。

## 低成本网站方案

教材音频可提前用 Azure Speech 生成并随 GitHub Pages 发布。播放时只读取静态 MP3，不调用语音 API。未收录的句子默认使用浏览器语音。当前仓库只有练习文本和空音频索引，尚未生成 Azure 音频。

1. 创建 Azure Speech F0 资源，取得密钥和区域。确认账户使用的定价层和区域。
2. 在本机设置环境变量 AZURE_SPEECH_KEY 和 AZURE_SPEECH_REGION。不要将密钥写入代码。
3. 在仓库根目录运行 `python3 _services/german-tts/generate.py`。
4. 将 assets/german-audio 下生成的 MP3 和 manifest.json 提交到网站仓库。页面会自动匹配教材句子。
5. 修改 lessons.json 可增加练习。脚本会复用相同声音和语气的已有音频。

默认使用德语 Conrad 声音，可在练习中设置 cheerful 或 sad 语气。生成会消耗 Azure 配额。未部署付费接口时，任意输入仍可使用浏览器朗读。
