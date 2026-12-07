import {FFT_SIZE,fft,hann} from "./voice-spectral.js";

const HOP = FFT_SIZE / 4;
const HALF = FFT_SIZE / 2;
const EPS = 1e-10;
const limit = (x,min,max) => Math.min(max,Math.max(min,x));
const smooth = (x,min,max) => {
  const t = limit((x - min) / (max - min),0,1);
  return t * t * (3 - 2 * t);
};

export function rms(samples) {
  let sum = 0;
  for (const value of samples) sum += value * value;
  return Math.sqrt(sum / samples.length);
}

export function highPass(samples,rate,hertz) {
  const decay = Math.exp(-2 * Math.PI * hertz / rate);
  let base = samples[0];
  return samples.map(sample => {
    base = decay * base + (1 - decay) * sample;
    return sample - base;
  });
}

function frequencyProfile(sampleRate) {
  return Array.from({length:HALF+1}, (_, bin) => {
    const hz = bin * sampleRate / FFT_SIZE;
    return {
      voice:smooth(hz,120,250) * (1 - smooth(hz,2350,2850)),
      presence:smooth(hz,2250,3000) * (1 - smooth(hz,4400,5400)),
      sibilance:smooth(hz,4250,5600) * (1 - smooth(hz,8200,9600)),
      bandpass:smooth(hz,28,105) * (1 - .75 * smooth(hz,8500,11000)),
    };
  });
}

function measure(real,imag,bands,profile) {
  bands.fill(0);
  for (let bin = 0; bin <= HALF; bin++) {
    const power = real[bin] ** 2 + imag[bin] ** 2;
    const weight = profile[bin];
    bands[0] += power * weight.voice;
    bands[1] += power * weight.presence;
    bands[2] += power * weight.sibilance;
  }
}

function localRms(source) {
  const levels = new Float64Array(Math.ceil(source.length / HOP) + 1);
  const windowEnergy = hann.reduce((sum,value) => sum + value ** 2,0);
  for (let frame = 0; frame < levels.length; frame++) {
    const from = frame * HOP - HALF;
    let power = 0;
    for (let i = Math.max(0,-from); i < Math.min(FFT_SIZE,source.length-from); i++) {
      power += (source[from+i] * hann[i]) ** 2;
    }
    levels[frame] = Math.sqrt(power / windowEnergy);
  }
  return levels;
}

function attenuation(source,generated,band,ceiling,minimum) {
  return limit(Math.sqrt((source[band] * ceiling + .005 * generated[0] + EPS) / (generated[band] + EPS)),minimum,1);
}

// Returns an additive, sample-aligned edit to the center of the original mix.
export function cleanDialogue(source,generated,rate) {
  const generatedLevel = rms(generated);
  if (!Number.isFinite(generatedLevel) || generatedLevel < .0001) return null;
  const length = source.length;
  const result = new Float32Array(length);
  const dry = highPass(source,rate,75);
  const levels = localRms(dry);
  const sorted = levels.slice().sort();
  const active = sorted[Math.floor(.8 * sorted.length)];
  const floor = Math.max(.00009,active * .038,Math.min(active * .10,sorted[Math.floor(.2 * sorted.length)] * 1.7));
  const norms = new Float32Array(length);
  const makeup = limit(rms(dry) / generatedLevel,.25,4);
  const profile = frequencyProfile(rate);
  const dryReal = new Float64Array(FFT_SIZE);
  const dryImag = new Float64Array(FFT_SIZE);
  const voiceReal = new Float64Array(FFT_SIZE);
  const voiceImag = new Float64Array(FFT_SIZE);
  const sourceBands = new Float64Array(3);
  const voiceBands = new Float64Array(3);
  const fade = Math.min(Math.floor(length / 4),Math.round(rate * .055));
  for (let frame = 0; frame < levels.length; frame++) {
    const from = frame * HOP - HALF;
    const first = Math.max(0,-from);
    const last = Math.min(FFT_SIZE,length-from);
    const activity = smooth(levels[frame],floor,floor * 3.1);
    for (let i = first; i < last; i++) norms[from+i] += hann[i] ** 2;
    if (activity === 0) continue;

    dryReal.fill(0);
    dryImag.fill(0);
    voiceReal.fill(0);
    voiceImag.fill(0);
    let voicePower = 0;
    let windowPower = 0;
    for (let i = first; i < last; i++) {
      dryReal[i] = dry[from+i] * hann[i];
      voiceReal[i] = generated[from+i] * hann[i] * makeup;
      voicePower += voiceReal[i] ** 2;
      windowPower += hann[i] ** 2;
    }
    const frameGain = Math.min(1,(levels[frame] * 1.38 + floor) / Math.sqrt(voicePower / windowPower + EPS));
    fft(dryReal,dryImag);
    fft(voiceReal,voiceImag);
    measure(dryReal,dryImag,sourceBands,profile);
    measure(voiceReal,voiceImag,voiceBands,profile);
    const presence = attenuation(sourceBands,voiceBands,1,.74,.45);
    const sibilance = attenuation(sourceBands,voiceBands,2,.65,.38);
    for (let bin = 0; bin < FFT_SIZE; bin++) {
      const weight = profile[Math.min(bin,FFT_SIZE-bin)];
      const gain = frameGain * weight.bandpass * (1 - weight.presence * (1 - presence))
        * (1 - weight.sibilance * (1 - sibilance));
      voiceReal[bin] = voiceReal[bin] * gain - dryReal[bin];
      voiceImag[bin] = voiceImag[bin] * gain - dryImag[bin];
    }
    fft(voiceReal,voiceImag,true);
    for (let i = first; i < last; i++) {
      result[from+i] += voiceReal[i] * hann[i] * activity / FFT_SIZE;
    }
  }
  for (let i = 0; i < length; i++) {
    result[i] *= smooth(Math.min(i,length-1-i),0,fade) / Math.max(EPS,norms[i]);
  }
  return result;
}
