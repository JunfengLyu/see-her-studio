"""Replace selected time ranges and remix the generated speech with original ambience."""
from functools import lru_cache
from difflib import SequenceMatcher
import re
import numpy as np
import sherpa_onnx as sherpa
import soundfile as sf
from scipy import signal, ndimage

from media import audio_array, changed_rate, ffmpeg, samples_exact, video_info
from roles import reference, spectrum
from settings import WEIGHTS
from speech import transcribe
from voice import converter

MIX_RATE = 48000
SEPARATION_RATE = 44100


@lru_cache(maxsize=1)
def separator():
    directory = WEIGHTS / "sherpa-onnx-spleeter-2stems-fp16"
    return sherpa.OfflineSourceSeparation(sherpa.OfflineSourceSeparationConfig(
        model=sherpa.OfflineSourceSeparationModelConfig(
            spleeter=sherpa.OfflineSourceSeparationSpleeterModelConfig(
                vocals=str(directory/"vocals.fp16.onnx"),
                accompaniment=str(directory/"accompaniment.fp16.onnx")),
            num_threads=2, provider="cpu")))


def dialogue_stem(block):
    original_channels = block.shape[1]
    x = block if original_channels == 2 else np.repeat(block, 2, axis=1)
    # Keep quiet archival dialogue in the separator's normal operating range.
    peak = float(np.max(np.abs(x)))
    gain = np.clip(.65 / max(peak, 1e-6), 1.0, 24.0)
    # Symmetric context for the separator, including extremely short turns.
    rs = changed_rate(x * gain, MIX_RATE, SEPARATION_RATE)
    if len(rs) < SEPARATION_RATE * 2:
        rs = samples_exact(rs, SEPARATION_RATE * 2)
    output = separator().process(sample_rate=SEPARATION_RATE,
                                 samples=np.ascontiguousarray(rs.T, dtype=np.float32))
    stem = np.asarray(output.stems[0].data, dtype=np.float32).T
    stem = samples_exact(changed_rate(stem, int(output.sample_rate), MIX_RATE), len(block)) / gain
    return stem if original_channels == 2 else stem.mean(axis=1, keepdims=True)


def trim_volume(wave, target):
    source_level = np.sqrt(np.mean(target ** 2) + 1e-10)
    new_level = np.sqrt(np.mean(wave ** 2) + 1e-10)
    return wave * np.clip(source_level / new_level, .28, 4.0)


def match_channel(wave, target_profile, strength):
    if strength <= 0:
        return wave
    source = changed_rate(wave, MIX_RATE, 16000)
    f, p = spectrum(source)
    norm = max(p[(f > 250) & (f < 2800)].mean(), 1e-8)
    target = target_profile.cpu().numpy()
    gain = ndimage.gaussian_filter1d(10 * np.log10((target + 1e-7) / (p / norm + 1e-7)), 6)
    gain = np.clip(gain, -7, 3.5) * strength
    # Roll off above the estimator's band. Use centered linear-phase FIR
    # so this modifier does not push a replacement out of its subtitle slot.
    freqs = np.r_[f, 11000, MIX_RATE/2]
    gain = np.r_[gain, min(-5*strength, gain[-1]), min(-10*strength, gain[-1])]
    fir = signal.firwin2(301, freqs/(MIX_RATE/2), 10**(gain/20))
    return signal.fftconvolve(wave, fir, mode="same").astype(np.float32)


def converted_dialogue(vc, original, stem, envelope, target, options, item, gain):
    dry = stem.mean(axis=1)
    scaled = dry * gain
    source = vc.speaker(scaled, MIX_RATE)
    check_cantonese = item["language"] == "yue" and bool(item["text"])
    expected = re.sub(r"[^\w]", "", item["text"])
    best_text, best_score = "", 0.
    variants = ((1., (1.,)), (.8, (1.,)), (.7, (1., .75)), (.55, (1., .8)), (.35, (.75,)))
    for strength, shares in variants if check_cantonese else ((1., (1.,)),):
        generated = vc.render(scaled, MIX_RATE, target["speaker"], student=options["student"],
                              source=source, strength=strength) / gain
        generated = match_channel(generated, target["power"], options["channel"])
        generated = trim_volume(generated, dry)
        difference = generated[:, None] - stem
        for share in shares:
            updated = np.clip(original + share * envelope * difference, -.995, .995)
            if not check_cantonese:
                return updated, strength, share, None, None
            check = changed_rate(updated.mean(axis=1), MIX_RATE, 16000)
            text = transcribe([check], "yue")[0]["text"]
            comparison = re.sub(r"[^\w]", "", text)
            if comparison == expected:
                return updated, strength, share, text, 1.
            score = SequenceMatcher(None, expected, comparison, autojunk=False).ratio()
            if score > best_score:
                best_text, best_score = text, score
    return original, 0., 0., best_text, best_score


def render_audio(source, dest, segments, options, progress=None):
    metadata = video_info(source)
    channels = 1 if metadata["channels"] == 1 else 2
    x = audio_array(source, MIX_RATE, channels, timeline=True)
    waveform = x.copy()
    vc = converter()
    edits = sorted(segments, key=lambda s:s["start"])
    cursor = -1
    metrics = []
    for index, item in enumerate(edits):
        film = item["role"]
        r = reference(film)
        a = max(0, round(item["start"] * MIX_RATE))
        b = min(len(x), round(item["end"] * MIX_RATE))
        if b - a < MIX_RATE * .48 or a < cursor:
            raise ValueError("所选台词的时间段过短，或与另一处替换重叠。")
        cursor = b
        context = round(.45 * MIX_RATE)
        anchor, limit = max(0, a-context), min(len(x), b+context)
        block = x[anchor:limit]
        separated = dialogue_stem(block)
        dry = separated[a-anchor:b-anchor].mean(axis=1)
        dry_rms = float(np.sqrt(np.mean(dry ** 2)))
        mixture_rms = float(np.sqrt(np.mean(x[a:b].mean(axis=1)**2)))
        if dry_rms < max(.00035, .09 * mixture_rms):
            raise ValueError("说话分离后的音量过低，请换一段对白更清晰的区间。")
        gain = np.clip(.055 / dry_rms, .65, 18.)
        # Use an unchanged stereo background residual. Frame boundaries and
        # nonselected audio samples remain outside the mix operation.
        fading = min(round(.038 * MIX_RATE), len(dry)//3)
        window = np.ones((len(dry), 1), dtype=np.float32)
        ramp = np.sin(np.linspace(0, np.pi/2, fading)) ** 2
        window[:fading, 0], window[-fading:, 0] = ramp, ramp[::-1]
        waveform[a:b], strength, share, check, score = converted_dialogue(
            vc, x[a:b], separated[a-anchor:b-anchor], window, r, options, item, gain)
        metrics.append({"start": a/MIX_RATE, "end": b/MIX_RATE, "role": film,
                        "voice_rms": dry_rms, "processed_samples": b-a, "voice_strength": strength,
                        "converted_share": share,
                        "review_text": check, "review_similarity": score})
        if progress:
            progress(.12 + .76*(index+1)/len(edits))
    audio_path = dest.with_name("replacement.wav")
    sf.write(audio_path, waveform, MIX_RATE, subtype="PCM_24")
    try:
        ffmpeg("-i", source, "-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
               "-movflags", "+faststart", dest)
    except RuntimeError:
        ffmpeg("-i", source, "-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-crf", "16", "-c:a", "aac", "-b:a", "256k",
               "-movflags", "+faststart", dest)
    return {"edits": metrics, "input_samples": int(len(x)), "output_samples": int(len(waveform)),
            "untouched_samples_equal": all(np.array_equal(x[a:b],waveform[a:b])
                                          for a,b in untouched(len(x),metrics)),
            "rate": MIX_RATE, "channels": channels}


def untouched(length, metrics):
    position = 0
    for m in metrics:
        start, end = round(m["start"]*MIX_RATE), round(m["end"]*MIX_RATE)
        yield position, start
        position = end
    yield position, length
