export const FFT_SIZE = 1024;
export const hann = Float64Array.from({length:FFT_SIZE}, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / FFT_SIZE));
const reversed = Uint16Array.from({length:FFT_SIZE}, (_, i) =>
  parseInt(i.toString(2).padStart(Math.log2(FFT_SIZE),"0").split("").reverse().join(""),2));
const cos = Float64Array.from({length:FFT_SIZE / 2}, (_, i) => Math.cos(2 * Math.PI * i / FFT_SIZE));
const sin = Float64Array.from({length:FFT_SIZE / 2}, (_, i) => Math.sin(2 * Math.PI * i / FFT_SIZE));

export function fft(real,imag,inverse = false) {
  const direction = inverse ? 1 : -1;
  for (let i = 0; i < FFT_SIZE; i++) {
    const j = reversed[i];
    if (i >= j) continue;
    const r = real[i];
    const v = imag[i];
    real[i] = real[j];
    imag[i] = imag[j];
    real[j] = r;
    imag[j] = v;
  }
  for (let width = 2; width <= FFT_SIZE; width *= 2) {
    const half = width / 2;
    const stride = FFT_SIZE / width;
    for (let start = 0; start < FFT_SIZE; start += width) {
      for (let j = 0; j < half; j++) {
        const low = start + j;
        const high = low + half;
        const twiddle = j * stride;
        const sine = direction * sin[twiddle];
        const r = real[high] * cos[twiddle] - imag[high] * sine;
        const v = real[high] * sine + imag[high] * cos[twiddle];
        real[high] = real[low] - r;
        imag[high] = imag[low] - v;
        real[low] += r;
        imag[low] += v;
      }
    }
  }
}
