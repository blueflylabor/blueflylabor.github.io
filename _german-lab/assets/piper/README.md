# Piper 德语浏览器资源

本网站默认使用 ONNX Runtime Web 1.17.3 和 Piper 音素转换 WASM，在浏览器工作线程中运行 Thorsten medium 德语模型。设置还可选择浏览器报告为本地服务的德语系统音色；应用不会列出云端音色。语音请求无需密钥。

## 来源与许可

- 模型及配置来自 [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/de/de_DE/thorsten/medium)。模型卡保存在 voice/MODEL_CARD，训练数据标注 CC0。
- ONNX Runtime 来自 [微软项目](https://github.com/microsoft/onnxruntime/tree/v1.17.3)，许可证和第三方声明在 licenses。
- WASM 和运行数据取自 [Piper 浏览器项目](https://github.com/piper-tts/piper-tts.github.io/tree/533f940c86e353b5504d34d62ab5107894271d3b)，其说明列出 @diffusionstudio/piper-wasm 1.0.0。
- [piper-wasm 源码及构建说明](https://github.com/diffusion-studio/piper-wasm)，[piper-phonemize](https://github.com/rhasspy/piper-phonemize)，[eSpeak NG](https://github.com/espeak-ng/espeak-ng)。eSpeak NG 使用 GPL，相关许可证在 licenses。WASM 上游未提供完整的固定版本构建清单，公开分发前应核对对应源码和全部依赖的许可要求。
