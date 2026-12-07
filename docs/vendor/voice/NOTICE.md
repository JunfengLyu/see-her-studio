# Browser voice dependencies

- [ONNX Runtime Web 1.22.0](https://www.npmjs.com/package/onnxruntime-web/v/1.22.0) runs the conversion graph on the CPU via WebAssembly. See its MIT license and third-party notices.
- [Mediabunny AAC encoder 1.66.5](https://www.npmjs.com/package/@mediabunny/aac-encoder/v/1.66.5) supplies AAC encoding when native WebCodecs cannot encode AAC. Its corresponding MPL-2.0 source and build instructions are in the linked distribution and [upstream repository](https://github.com/Vanilagy/mediabunny/tree/main/packages/aac-encoder). Its FFmpeg notices are distributed in `ffmpeg/`.
