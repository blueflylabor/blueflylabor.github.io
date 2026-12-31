# 本机 Jekyll 预览

本机需要 Ruby、Jekyll 4 和 curl。脚本将插件安装到 .jekyll-local，首次运行需要网络。

```sh
sh _scripts/jekyll-local.sh serve --host 127.0.0.1 --port 4000
```

打开 http://127.0.0.1:4000/german/ 。保存文件后 Jekyll 会重新构建。按 Ctrl+C 停止服务。

仅构建可以运行

```sh
sh _scripts/jekyll-local.sh build
```

生成目录为 .jekyll-local/site。预览使用系统 Jekyll 和 Kramdown，插件版本见脚本。GitHub Pages 的锁定环境使用 Jekyll 3 和 Redcarpet，发布前需在该环境再检查一次。

在德语页面点击「离线语音设置」，下载离线包后可断网使用 Piper。离线缓存属于当前浏览器和站点来源。
