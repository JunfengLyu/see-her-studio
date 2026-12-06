# 浏览器语音识别依赖

- sherpa-onnx JavaScript 封装和 WASM 来自 [官方 ASR 浏览器构建 9d5fc71](https://huggingface.co/spaces/k2-fsa/web-assembly-vad-asr-sherpa-onnx-zh-zipformer-ctc/tree/9d5fc71d88ab1222ed1af2274fb194592af48455)。WASM 保持原样。Emscripten JavaScript 去掉了打包的 Zipformer 权重预加载，独立作用域中的 ASR 和 VAD 封装由工作线程加载。[Apache-2.0 许可](sherpa-onnx-LICENSE)
- Silero VAD 权重来自 [sherpa-onnx 发布资源](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)。[MIT 许可](silero-vad-LICENSE)
- Mediabunny 为 [1.66.5 发布包](https://registry.npmjs.org/mediabunny/-/mediabunny-1.66.5.tgz)中的 `dist/bundles/mediabunny.min.mjs`。发布包含完整的模块源码。[MPL-2.0 许可](mediabunny-LICENSE)
- SenseVoiceSmall INT8 权重由浏览器直接从 [官方 sherpa-onnx 模型发布仓库](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07)加载。
