# 德语离线学习页面

打开 /german/，展开「朗读声音设置」，点击「下载或更新离线包」。下载约 92 MB 的语音资源及页面文件，成功后自动选择 Piper。首次合成需要加载模型，速度取决于设备。之后可以关闭网络并重新打开本页。离线缓存属于当前浏览器和设备，浏览器可能在存储空间不足时清除它。

Piper 使用 Thorsten 德语单人声音，语调变化有限。播放速度可调。浏览器语音是否能离线使用取决于系统，Piper 模式在离线包下载完成后可本地合成。自由查词优先查本地词库和已有缓存，其他查询联网使用 MyMemory。ElevenLabs 选项需要单独配置，属于可选在线服务。

## 维护

- 修改 assets/german-audio/lessons.json 添加情景句子和中文。
- 修改 assets/german-audio/dictionary.json 添加离线词汇。
- 语音资源位于 assets/piper，来源及许可说明见该目录 README。
- 更新资源版本时修改 german-sw.js 中的缓存名称。用户可重新下载离线包以获取新版页面资源。
- GitHub Pages 使用 HTTPS，可托管这些静态文件。模型约 63 MB，超过 GitHub 建议的单文件大小，但低于普通 Git 的 100 MB 限制。发布前检查仓库和 Pages 的容量限制。
