const RATE = 16000;
const VENDOR = new URL("./vendor/asr/", self.location.href);
const MODEL = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17" +
  "/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/";
const MODEL_SIZE = 239233841;
const CACHE_NAME = "see-her-sensevoice-v1";
let runtime;
let initialized;
let recognizer;
let activeLanguage;

function progress(message) {
  self.postMessage({kind:"progress",message});
}

async function modelBytes() {
  const address = MODEL + "model.int8.onnx";
  const cache = await self.caches?.open(CACHE_NAME).catch(() => null);
  const cached = await cache?.match(address).catch(() => null);
  if (cached) {
    progress("正在读取已缓存的识别模型");
    const buffer = await cached.arrayBuffer();
    if (buffer.byteLength === MODEL_SIZE) return new Uint8Array(buffer);
    await cache.delete(address);
  }
  const abort = new AbortController();
  let timeout;
  function watchDownload() {
    clearTimeout(timeout);
    timeout = setTimeout(() => abort.abort(),60000);
  }
  watchDownload();
  let storing;
  try {
    progress("首次下载识别模型（约 239 MB）· 0%");
    const response = await fetch(address,{signal:abort.signal});
    if (!response.ok || !response.body) throw new Error("Model fetch failed");
    if (cache) storing = cache.put(address, response.clone()).catch(() => {});
    const stream = response.body.getReader();
    const buffer = new Uint8Array(MODEL_SIZE);
    let received = 0;
    let reported = -1;
    while (true) {
      const {done,value} = await stream.read();
      if (done) break;
      watchDownload();
      buffer.set(value,received);
      received += value.length;
      const percent = Math.floor(received / MODEL_SIZE * 100);
      if (percent !== reported) {
        progress("首次下载识别模型（约 239 MB）· " + percent + "%");
        reported = percent;
      }
    }
    if (received !== MODEL_SIZE) throw new Error("Incomplete model");
    if (storing) await storing;
    return buffer;
  } catch (error) {
    abort.abort();
    if (storing) await storing;
    await cache?.delete(address).catch(() => {});
    throw new Error("识别模型下载中断。请检查网络后重试，或在本地工作台识别。");
  } finally {
    clearTimeout(timeout);
  }
}

async function readAsset(url) {
  const response = await fetch(url,{signal:AbortSignal.timeout(45000)});
  if (!response.ok) throw new Error("无法加载语音识别资源。请检查网络后重试。");
  return new Uint8Array(await response.arrayBuffer());
}

function startRuntime() {
  if (runtime) return runtime;
  runtime = new Promise((resolve,reject) => {
    self.Module = {
      noInitialRun: true,
      locateFile: name => new URL(name,VENDOR).href,
      onRuntimeInitialized: () => resolve(self.Module),
      onAbort: reject
    };
    importScripts(new URL("sherpa-runtime.js",VENDOR).href,
      new URL("sherpa-onnx-asr.js",VENDOR).href,new URL("sherpa-onnx-vad.js",VENDOR).href);
  });
  return runtime;
}

function initialize() {
  if (!initialized) {
    initialized = Promise.all([
      startRuntime(),modelBytes(),readAsset(MODEL+"tokens.txt"),readAsset(new URL("silero_vad.onnx",VENDOR))
    ]).then(([module,model,tokens,vad]) => {
      progress("正在初始化语音识别");
      for (const [name,bytes] of [["sensevoice.onnx",model],["tokens.txt",tokens],["silero.onnx",vad]]) {
        module.FS_createDataFile("/",name,bytes,true,false,true);
      }
      return module;
    }).catch(error => {
      initialized = undefined;
      throw error;
    });
  }
  return initialized;
}

function voiceRanges(module,samples) {
  const windowSize = 512;
  const detector = new self.SherpaVad({
    sileroVad:{model:"/silero.onnx",threshold:.5,minSilenceDuration:.28,minSpeechDuration:.22,
      maxSpeechDuration:10,windowSize},
    sampleRate:RATE,bufferSizeInSeconds:30
  },module);
  if (!detector.handle) throw new Error("无法初始化对白检测。");
  const ranges = [];
  function drain() {
    while (!detector.isEmpty()) {
      const {start,samples:segment} = detector.front();
      detector.pop();
      ranges.push([start,Math.min(samples.length,start+segment.length)]);
    }
  }
  try {
    const window = new Float32Array(windowSize);
    for (let offset=0;offset<samples.length;offset+=windowSize) {
      const frame = samples.subarray(offset,offset+windowSize);
      if (frame.length < windowSize) {
        window.set(frame);
        detector.acceptWaveform(window);
      } else detector.acceptWaveform(frame);
      drain();
    }
    detector.flush();
    drain();
    return ranges;
  } finally {
    detector.free();
  }
}

function raiseQuietAudio(samples) {
  const block = Math.floor(.16 * RATE);
  const levels = [];
  for (let i=0;i+block<=samples.length;i+=block) {
    let energy = 0;
    for (let j=i;j<i+block;j+=4) energy += samples[j]**2;
    const level = Math.sqrt(energy/(block/4));
    if (level >= .00012) levels.push(level);
  }
  levels.sort((a,b)=>a-b);
  const level = levels[Math.floor(.75*levels.length)] || 0;
  if (level < .00012) return false;
  const gain = Math.max(1,Math.min(12,.035/level));
  if (gain > 1) {
    for (let i=0;i<samples.length;i++) samples[i] = Math.max(-1,Math.min(1,samples[i]*gain));
  }
  return true;
}

function decode(module,samples,language,singleLine) {
  if (!recognizer || activeLanguage !== language) {
    recognizer?.free();
    recognizer = new self.SherpaOfflineRecognizer({
      modelConfig:{tokens:"/tokens.txt",numThreads:1,debug:0,provider:"cpu",
        senseVoice:{model:"/sensevoice.onnx",language,useInverseTextNormalization:1}}
    },module);
    if (!recognizer.handle) {
      recognizer = undefined;
      throw new Error("无法加载语音识别模型。");
    }
    activeLanguage = language;
  }
  const ranges = singleLine ? [[0,samples.length]] : voiceRanges(module,samples);
  const rows = [];
  const pad = Math.round(.10 * RATE);
  for (let index=0;index<ranges.length;index++) {
    if (!singleLine) progress("正在识别第 " + (index+1) + "／" + ranges.length + " 段对白");
    const [first,last] = ranges[index];
    const clipStartsWithinLine = index === 0 && first < RATE * .65;
    const start = clipStartsWithinLine ? 0 : Math.max(first-pad,index ? ranges[index-1][1] : 0);
    const end = Math.min(last+pad,ranges[index+1]?.[0] ?? samples.length);
    if (end-start < RATE*.25) continue;
    const stream = recognizer.createStream();
    try {
      stream.acceptWaveform(RATE,samples.subarray(start,end));
      recognizer.decode(stream);
      const result = recognizer.getResult(stream);
      const text = result.text.replace(/<\|.*?\|>/g,"").trim();
      if (text && !/bgm|music|nospeech/i.test(result.event || "")) {
        rows.push({id:String(rows.length+1),text,start:start/RATE,end:end/RATE,language,overlap:0});
      }
    } finally {
      stream.free();
    }
  }
  return rows;
}

self.onmessage = async ({data:{samples,language,singleLine}}) => {
  try {
    const rows = raiseQuietAudio(samples) ? decode(await initialize(),samples,language,singleLine) : [];
    self.postMessage({kind:"result",rows});
  } catch (error) {
    self.postMessage({kind:"error",message:error instanceof Error ? error.message : "浏览器无法完成语音识别。"});
  }
};
