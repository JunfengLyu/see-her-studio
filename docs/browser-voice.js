import {
  ALL_FORMATS, AudioBufferSink, AudioBufferSource, BlobSource, BufferTarget, canEncodeAudio,
  EncodedPacketSink, EncodedVideoPacketSource, Input, Mp4OutputFormat, Output
} from "./vendor/asr/mediabunny.mjs";

const RATE = 48000;
const AUDIO_BITRATE = 192000;
let worker;

const clamp = (value, limit = 1) => Math.max(-limit, Math.min(limit,value));
const readMedia = file => new Input({source:new BlobSource(file), formats:ALL_FORMATS});

async function readAudio(file) {
  const input = readMedia(file);
  try {
    const video = await input.getPrimaryVideoTrack();
    const audio = await input.getPrimaryAudioTrack();
    if (!video || !audio) throw new Error("需要同时包含画面和音轨的影片。");
    const tracks = [video,audio];
    const origin = Math.max(0,await input.getFirstTimestamp(tracks));
    const end = await input.computeDuration(tracks);
    const length = Math.round((end - origin) * RATE);
    if (length <= 0 || length > 600.05 * RATE) throw new Error("请使用不超过 10 分钟的影片。");
    const channels = Array.from({length:Math.min(2,await audio.getNumberOfChannels())},() => new Float32Array(length));
    if (!channels.length) throw new Error("这个片段没有可解码的音轨。");
    try {
      let decoded = false;
      for await (const {buffer,timestamp} of new AudioBufferSink(audio).buffers()) {
        decoded = true;
        const offset = Math.round((timestamp - origin) * RATE);
        const start = Math.max(0,offset);
        const end = Math.min(length, offset + Math.round(buffer.length * RATE / buffer.sampleRate));
        const stride = buffer.sampleRate / RATE;
        for (let channel = 0; channel < channels.length; channel++) {
          const data = buffer.getChannelData(channel);
          if (stride === 1) {
            if (end > start) channels[channel].set(data.subarray(start-offset,end-offset),start);
            continue;
          }
          for (let i = start; i < end; i++) {
            const index = (i - offset) * stride;
            const left = Math.min(data.length - 1,Math.floor(index));
            const right = Math.min(data.length - 1,left + 1);
            channels[channel][i] = data[left] + (data[right] - data[left]) * (index - left);
          }
        }
      }
      if (!decoded) throw new Error("空音轨");
    } catch (error) {
      if (file.size > 96 * 1024**2 || typeof OfflineAudioContext !== "function") throw error;
      const data = await new OfflineAudioContext(1,1,RATE).decodeAudioData(await file.arrayBuffer());
      const offset = Math.round(Math.max(0,await audio.getFirstTimestamp() - origin) * RATE);
      for (let channel = 0; channel < channels.length; channel++) {
        channels[channel].fill(0);
        if (offset < length) channels[channel].set(
          data.getChannelData(Math.min(channel,data.numberOfChannels - 1)).subarray(0,length-offset),offset);
      }
    }
    return {channels, origin};
  } finally {
    input.dispose();
  }
}

function convert(samples,role,strength,report) {
  if (!worker) {
    const script = new URL("./voice-worker.js",import.meta.url);
    script.search = new URL(import.meta.url).search;
    worker = new Worker(script,{type:"module"});
  }
  return new Promise((resolve,reject) => {
    worker.onmessage = ({data}) => {
      if (data.kind === "progress") report(data.message);
      if (data.kind === "result") resolve(data.wave);
      if (data.kind === "error") reject(new Error(data.message));
    };
    worker.onerror = () => {
      worker.terminate();
      worker = undefined;
      reject(new Error("浏览器无法启动换声模型。请重试。"));
    };
    worker.postMessage({samples,rate:RATE,role,strength},[samples.buffer]);
  });
}

function rms(samples) {
  let sum = 0;
  for (const value of samples) sum += value * value;
  return Math.sqrt(sum / samples.length);
}

function normalizedText(text) {
  return text.normalize("NFKC").replace(/[^\p{L}\p{N}]/gu,"").toLowerCase();
}

async function matchesCantonese(signal,text,report) {
  const {recognizeSamples} = await import("./browser-asr.js" + new URL(import.meta.url).search);
  const samples = new Float32Array(Math.floor(signal.length / 3));
  if (samples.length < 4000) return false;
  for (let i = 0; i < samples.length; i++) {
    samples[i] = (signal[i*3] + signal[i*3+1] + signal[i*3+2]) / 3;
  }
  const reported = await recognizeSamples(samples,"yue",report,true);
  return normalizedText(reported.map(row => row.text).join("")) === normalizedText(text);
}

async function editLine(channels,row,role,report) {
  const length = channels[0].length;
  const start = Math.max(0,Math.min(length,Math.round(row.start * RATE)));
  const end = Math.min(length,Math.round(row.end * RATE));
  if (end - start < RATE * .15) throw new Error("所选台词太短，无法稳定换声。");
  const mid = new Float32Array(end - start);
  for (const channel of channels) {
    for (let i = 0; i < mid.length; i++) mid[i] += channel[start+i] / channels.length;
  }
  const sourceRms = rms(mid);
  if (sourceRms < .0001) throw new Error("所选台词几乎没有声音，无法换声。");
  const normalize = Math.min(18,.07 / sourceRms);
  const fade = Math.min(Math.floor(mid.length / 4),Math.round(.04 * RATE));
  const cantonese = row.language === "yue";
  for (const strength of cantonese ? [.85,.60,.40] : [1]) {
    report("正在更换所选台词的声音");
    const changed = await convert(mid.map(x => clamp(x * normalize)),role,strength,report);
    const changedRms = rms(changed);
    if (!Number.isFinite(changedRms) || changedRms < .0001) continue;
    const gain = Math.min(5,sourceRms / changedRms);
    const delta = changed.map((sample,i) => {
      const position = Math.min(i,changed.length - 1 - i,fade) / fade;
      const fadeGain = .5 - .5 * Math.cos(Math.PI * position);
      return fadeGain * (sample * gain - mid[i]);
    });
    if (!cantonese) return {start,delta,retained:false};
    const shares = strength >= .60 ? [1,.7] : [1,.7,.55];
    for (const share of shares) {
      report("正在复核粤语台词");
      const replacement = share === 1 ? delta : delta.map(value => value * share);
      if (await matchesCantonese(mid.map((value,i) => value + replacement[i]),row.text,report)) {
        return {start,delta:replacement,retained:false,blended:share < 1};
      }
    }
  }
  if (cantonese) return {start,delta:new Float32Array(mid.length),retained:true};
  throw new Error("这句台词未能生成清晰的换声结果。");
}

function writeWav(channels,{start,delta}) {
  const bytes = delta.length * channels.length * 2;
  const wav = new DataView(new ArrayBuffer(44 + bytes));
  wav.setUint32(0,0x52494646);
  wav.setUint32(4,36 + bytes,true);
  wav.setUint32(8,0x57415645);
  wav.setUint32(12,0x666d7420);
  wav.setUint32(16,16,true);
  wav.setUint16(20,1,true);
  wav.setUint16(22,channels.length,true);
  wav.setUint32(24,RATE,true);
  wav.setUint32(28,RATE * channels.length * 2,true);
  wav.setUint16(32,channels.length * 2,true);
  wav.setUint16(34,16,true);
  wav.setUint32(36,0x64617461);
  wav.setUint32(40,bytes,true);
  let offset = 44;
  for (let i = 0; i < delta.length; i++) {
    for (const channel of channels) {
      wav.setInt16(offset,Math.round(clamp(channel[start+i] + delta[i]) * 32767),true);
      offset += 2;
    }
  }
  return new Blob([wav],{type:"audio/wav"});
}

async function mux(file,{channels,origin},edits,report) {
  const format = new Mp4OutputFormat({fastStart:false});
  const input = readMedia(file);
  const output = new Output({format,target:new BufferTarget()});
  try {
    const video = await input.getPrimaryVideoTrack();
    const codec = await video.getCodec();
    const config = await video.getDecoderConfig();
    if (!config || !format.getSupportedVideoCodecs().includes(codec)) {
      throw new Error("这个视频编码无法直接导出为 MP4。请使用 H.264 MP4 影片。");
    }
    const audioConfig = {bitrate:AUDIO_BITRATE,numberOfChannels:channels.length,sampleRate:RATE};
    if (!await canEncodeAudio("aac",audioConfig)) {
      const {registerAacEncoder} = await import("./vendor/voice/mediabunny-aac-encoder.min.mjs");
      registerAacEncoder();
    }
    const videoSource = new EncodedVideoPacketSource(codec);
    const audioSource = new AudioBufferSource({codec:"aac",bitrate:AUDIO_BITRATE});
    output.addVideoTrack(videoSource,{transformationMatrix:await video.getTransformationMatrix()});
    output.addAudioTrack(audioSource);
    await output.start();
    let first = true;
    const copyVideo = async () => {
      for await (const packet of new EncodedPacketSink(video).packets()) {
        await videoSource.add(packet.clone({timestamp:packet.timestamp-origin}),first ? {decoderConfig:config} : undefined);
        first = false;
      }
      videoSource.close();
    };
    const encodeAudio = async () => {
      const total = channels[0].length;
      for (let offset = 0; offset < total; offset += RATE) {
        const length = Math.min(RATE,total-offset);
        const buffer = new AudioBuffer({length,numberOfChannels:channels.length,sampleRate:RATE});
        for (let channel = 0; channel < channels.length; channel++) {
          buffer.copyToChannel(channels[channel].subarray(offset,offset+length),channel);
          const data = buffer.getChannelData(channel);
          for (const {start,delta} of edits) {
            const from = Math.max(offset,start);
            const to = Math.min(offset+length,start+delta.length);
            for (let i = from; i < to; i++) data[i-offset] = clamp(data[i-offset] + delta[i-start]);
          }
        }
        report("正在合成完整影片 · " + Math.round(100 * offset / total) + "%");
        await audioSource.add(buffer);
      }
      audioSource.close();
    };
    await Promise.all([copyVideo(),encodeAudio()]);
    await output.finalize();
    return new Blob([output.target.buffer],{type:"video/mp4"});
  } catch (error) {
    if (output.state === "started") await output.cancel();
    throw error;
  } finally {
    input.dispose();
  }
}

export async function createVoiceProject(file,report) {
  report("正在读取原始音轨");
  const media = await readAudio(file);
  const cache = new Map();
  const getEdit = async (row,role) => {
    const cached = cache.get(row.id);
    if (cached?.role === role) return cached.edit;
    const edit = await editLine(media.channels,row,role,report);
    cache.set(row.id,{role,edit});
    return edit;
  };
  return {
    async preview(row,role) {
      const edit = await getEdit(row,role);
      return {blob:writeWav(media.channels,edit),retained:edit.retained,blended:edit.blended};
    },
    async export(rows,assignments) {
      const edits = [];
      const selected = rows.filter(row => assignments[row.id]);
      for (const row of selected) edits.push(await getEdit(row,assignments[row.id]));
      return {
        blob:await mux(file,media,edits,report),
        retained:edits.filter(edit => edit.retained).length,
        blended:edits.filter(edit => edit.blended).length
      };
    }
  };
}
