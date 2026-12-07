import * as ort from "./vendor/voice/ort.wasm.min.mjs";

const SIZE = 1024;
const HOP = 256;
const MODEL_RATE = 22050;
const PAD = (SIZE - HOP) / 2;
const window = Float64Array.from({length:SIZE}, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / SIZE));
const reverse = Uint16Array.from({length:SIZE}, (_, i) =>
  parseInt(i.toString(2).padStart(10,"0").split("").reverse().join(""), 2));
const cos = Float64Array.from({length:SIZE / 2}, (_, i) => Math.cos(-2 * Math.PI * i / SIZE));
const sin = Float64Array.from({length:SIZE / 2}, (_, i) => Math.sin(-2 * Math.PI * i / SIZE));
let model;

function resample(signal, from, to, length = Math.round(signal.length * to / from)) {
  const result = new Float32Array(length);
  const cutoff = Math.min(1, to / from) * .95;
  const radius = Math.ceil(12 / cutoff);
  const sinc = x => x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
  for (let i = 0; i < length; i++) {
    const source = i * from / to;
    if (source >= signal.length) break;
    let sum = 0;
    let weight = 0;
    for (let j = Math.ceil(source - radius); j <= source + radius; j++) {
      const offset = source - j;
      const gain = sinc(offset * cutoff) * (.5 + .5 * Math.cos(Math.PI * offset / radius));
      sum += signal[Math.min(signal.length - 1, Math.max(0, j))] * gain;
      weight += gain;
    }
    result[i] = sum / weight;
  }
  return result;
}

function spectrogram(signal) {
  const frames = Math.floor(signal.length / HOP);
  const bins = SIZE / 2 + 1;
  const spectrum = new Float32Array(bins * frames);
  const real = new Float64Array(SIZE);
  const imag = new Float64Array(SIZE);
  for (let frame = 0; frame < frames; frame++) {
    imag.fill(0);
    for (let i = 0; i < SIZE; i++) {
      let index = frame * HOP + i - PAD;
      if (index < 0) index = -index;
      else if (index >= signal.length) index = 2 * signal.length - 2 - index;
      real[reverse[i]] = signal[index] * window[i];
    }
    for (let width = 2; width <= SIZE; width *= 2) {
      const half = width / 2;
      const step = SIZE / width;
      for (let start = 0; start < SIZE; start += width) {
        for (let j = 0; j < half; j++) {
          const low = start + j;
          const high = low + half;
          const twiddle = j * step;
          const r = real[high] * cos[twiddle] - imag[high] * sin[twiddle];
          const v = real[high] * sin[twiddle] + imag[high] * cos[twiddle];
          real[high] = real[low] - r;
          imag[high] = imag[low] - v;
          real[low] += r;
          imag[low] += v;
        }
      }
    }
    for (let k = 0; k < bins; k++) {
      spectrum[k * frames + frame] = Math.sqrt(real[k] ** 2 + imag[k] ** 2 + 1e-6);
    }
  }
  return new ort.Tensor("float32", spectrum, [1,bins,frames]);
}

async function initialize() {
  self.postMessage({kind:"progress", message:"正在加载换声模型，首次约 45 MB"});
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./vendor/voice/",import.meta.url).href;
  const base = new URL("./models/voice/",import.meta.url);
  const roleRequest = fetch(new URL("roles.json",base)).then(response => {
    if (!response.ok) throw new Error("角色向量加载失败");
    return response.json();
  });
  const [session,roles] = await Promise.all([
    ort.InferenceSession.create(new URL("openvoice-v2-int8.onnx",base).href,{executionProviders:["wasm"]}),
    roleRequest
  ]);
  return {session,roles};
}

self.onmessage = async ({data:{samples,rate,role,strength}}) => {
  try {
    model ||= initialize().catch(error => { model = undefined; throw error; });
    const {session,roles} = await model;
    const converted = resample(samples,rate,MODEL_RATE);
    const input = new Float32Array(Math.max(SIZE,Math.ceil(converted.length / HOP) * HOP));
    input.set(converted);
    const spec = spectrogram(input);
    const target = new ort.Tensor("float32",Float32Array.from(roles[role]),[1,256,1]);
    const mix = new ort.Tensor("float32",Float32Array.of(strength),[1]);
    let output;
    try {
      ({waveform:output} = await session.run({spectrogram:spec,target,strength:mix}));
      const wave = resample(output.data,MODEL_RATE,rate,samples.length);
      self.postMessage({kind:"result",wave},[wave.buffer]);
    } finally {
      output?.dispose();
      spec.dispose();
      target.dispose();
      mix.dispose();
    }
  } catch (error) {
    console.error(error);
    self.postMessage({kind:"error",message:"换声模型运行失败。请重试，或用桌面浏览器打开工作台。"});
  }
};
