import {ALL_FORMATS, AudioBufferSink, BlobSource, Input} from "./vendor/asr/mediabunny.mjs";

const RATE = 16000;
const MAX_SECONDS = 600;
let worker;

class MediaError extends Error {}

function mono(buffer, destination, offset) {
  const channels = Array.from({length:buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  const stride = buffer.sampleRate / RATE;
  const start = Math.max(0,Math.round(offset));
  const end = Math.min(destination.length,Math.round(offset + buffer.length / stride));
  for (let i = start; i < end; i++) {
    const a = Math.max(0,Math.min(buffer.length - 1,Math.floor((i - offset) * stride)));
    const b = Math.min(buffer.length,Math.max(a + 1,Math.floor((i + 1 - offset) * stride)));
    let value = 0;
    for (const channel of channels) {
      for (let j = a; j < b; j++) value += channel[j];
    }
    destination[i] = value / ((b - a) * channels.length);
  }
}

function checkedLength(duration) {
  if (!Number.isFinite(duration) || duration <= 0) throw new MediaError("无法读取影片音轨的时长。");
  if (duration > MAX_SECONDS + .05) throw new MediaError("请使用不超过 10 分钟的片段。");
  return Math.ceil(duration * RATE);
}

async function decodeTrack(file) {
  const input = new Input({source:new BlobSource(file), formats:ALL_FORMATS});
  try {
    const audio = await input.getPrimaryAudioTrack();
    if (!audio) throw new MediaError("这个片段没有音轨。");
    if (!await audio.canDecode()) throw new Error("Audio codec unavailable");
    const video = await input.getPrimaryVideoTrack();
    const tracks = video ? [video, audio] : [audio];
    const origin = Math.max(0,await input.getFirstTimestamp(tracks));
    const end = await input.computeDuration(tracks);
    const samples = new Float32Array(checkedLength(end - origin));
    const sink = new AudioBufferSink(audio);
    let decoded = false;
    for await (const {buffer,timestamp} of sink.buffers()) {
      mono(buffer,samples,(timestamp - origin) * RATE);
      decoded = true;
    }
    if (!decoded) throw new Error("Empty decoded audio track");
    return samples;
  } finally {
    input.dispose();
  }
}

async function decodeAudio(file) {
  try {
    return await decodeTrack(file);
  } catch (error) {
    if (error instanceof MediaError) throw error;
    if (file.size <= 96 * 1024**2 && typeof OfflineAudioContext === "function") {
      try {
        const context = new OfflineAudioContext(1,1,RATE);
        const audio = await context.decodeAudioData(await file.arrayBuffer());
        const samples = new Float32Array(checkedLength(audio.duration));
        mono(audio,samples,0);
        return samples;
      } catch (fallbackError) {
        if (fallbackError instanceof MediaError) throw fallbackError;
      }
    }
    throw new Error("浏览器暂时无法解码这段音轨。请试用含 AAC 音轨的 MP4，或在本地工作台识别。");
  }
}

export async function transcribeVideo(file, language, report) {
  report("正在读取影片音轨");
  return recognizeSamples(await decodeAudio(file),language,report);
}

export async function recognizeSamples(samples, language, report, singleLine = false) {
  if (!worker) {
    const script = new URL("./transcribe-worker.js",import.meta.url);
    script.search = new URL(import.meta.url).search;
    worker = new Worker(script);
  }
  return new Promise((resolve,reject) => {
    worker.onmessage = ({data}) => {
      if (data.kind === "progress") report(data.message);
      if (data.kind === "result") resolve(data.rows);
      if (data.kind === "error") reject(new Error(data.message));
    };
    worker.onerror = () => {
      worker.terminate();
      worker = undefined;
      reject(new Error("浏览器未能启动语音识别。可以重试，或在本地工作台识别。"));
    };
    worker.postMessage({samples,language,singleLine},[samples.buffer]);
  });
}
