"""Local diarization and multilingual ASR for sample-accurate edit regions."""
from functools import lru_cache
import math
import re

import numpy as np
import sherpa_onnx as sherpa

from settings import WEIGHTS

RATE = 16000
ASR_PATH = WEIGHTS / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SEGMENT_PATH = WEIGHTS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMBEDDING = WEIGHTS / "campplus.onnx"
VAD_PATH = WEIGHTS / "silero_vad.onnx"
LANGUAGES = {"auto", "zh", "yue", "en", "ja", "ko"}


@lru_cache(maxsize=3)
def recognizer(language):
    return sherpa.OfflineRecognizer.from_sense_voice(
        model=str(ASR_PATH / "model.int8.onnx"), tokens=str(ASR_PATH / "tokens.txt"),
        language=language, num_threads=3, use_itn=True)


@lru_cache(maxsize=1)
def diarizer():
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(SEGMENT_PATH)), num_threads=3),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(EMBEDDING), num_threads=2),
        clustering=sherpa.FastClusteringConfig(num_clusters=-1, threshold=0.51),
        min_duration_on=0.30, min_duration_off=0.26)
    if not config.validate():
        raise RuntimeError("说话人分离模型文件不完整。")
    return sherpa.OfflineSpeakerDiarization(config)


@lru_cache(maxsize=1)
def embedding_extractor():
    return sherpa.SpeakerEmbeddingExtractor(
        sherpa.SpeakerEmbeddingExtractorConfig(model=str(EMBEDDING), num_threads=2))


def embed(wave):
    stream = embedding_extractor().create_stream()
    stream.accept_waveform(RATE, np.ascontiguousarray(wave, dtype=np.float32))
    stream.input_finished()
    result = np.array(embedding_extractor().compute(stream), dtype=np.float32)
    return result / max(np.linalg.norm(result), 1e-6)


def identify_turns(wave):
    x = np.ascontiguousarray(wave, dtype=np.float32)
    if len(x) < RATE:
        x = np.pad(x, (0, RATE - len(x)))
    result = diarizer().process(x).sort_by_start_time()
    return [(float(s.start), float(s.end), int(s.speaker)) for s in result]


def voice_activity(wave):
    config = sherpa.VadModelConfig()
    config.silero_vad.model = str(VAD_PATH)
    config.silero_vad.min_silence_duration = .26
    config.silero_vad.min_speech_duration = .24
    config.sample_rate = RATE
    detector = sherpa.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    width = config.silero_vad.window_size
    padded = np.pad(wave, (0, -len(wave) % width))

    def drain():
        while not detector.empty():
            entry = detector.front
            yield entry.start / RATE, min(len(wave), entry.start + len(entry.samples)) / RATE
            detector.pop()

    spans = []
    for i in range(0, len(wave), width):
        detector.accept_waveform(padded[i:i + width])
        if not detector.empty():
            spans.extend(drain())
    detector.flush()
    spans.extend(drain())
    return spans


def upload_turns(wave):
    turns = identify_turns(wave)
    if not VAD_PATH.is_file():
        return turns
    unmatched = []
    for a, b in voice_activity(wave):
        hits = [(i, min(b, e) - max(a, s)) for i, (s, e, _) in enumerate(turns)
                if min(b, e) > max(a, s)]
        if len(hits) == 1 and hits[0][1] >= .45:
            i = hits[0][0]
            s, e, label = turns[i]
            lower = max((end for _, end, _ in turns if end <= s), default=0.)
            upper = min((start for start, _, _ in turns if start >= e), default=len(wave) / RATE)
            turns[i] = (min(s, max(a, s - .36, lower)),
                        max(e, min(b, e + .36, upper)), label)
        elif not hits and b - a >= .55:
            unmatched.append((a, b))
    if unmatched:
        exemplars = {}
        label = max((speaker for _, _, speaker in turns), default=-1) + 1
        for a, b, speaker in turns:
            if b - a >= .65:
                samples = wave[round(a * RATE):round(min(b, a + 4) * RATE)]
                exemplars.setdefault(speaker, []).append(embed(samples))
        for a, b in unmatched:
            vector = embed(wave[round(a * RATE):round(min(b, a + 4) * RATE)])
            scores = [(float(np.median([v @ vector for v in examples])), speaker)
                      for speaker, examples in exemplars.items()]
            similarity, speaker = max(scores, default=(-1., -1))
            if similarity < .55:
                speaker, label = label, label + 1
            exemplars.setdefault(speaker, []).append(vector)
            turns.append((a, b, speaker))
    return sorted(turns)


def limit_duration(wave, start, end, maximum=8.0):
    count = math.ceil((end - start) / maximum)
    if count <= 1:
        return [(start, end)]
    points = [start]
    for middle in np.linspace(start, end, count + 1)[1:-1]:
        times = np.linspace(middle - 0.4, middle + 0.4, 21)
        rms = [np.mean(wave[round((t - .035) * RATE):round((t + .035) * RATE)] ** 2)
               for t in times]
        points.append(float(times[np.argmin(rms)]))
    points.append(end)
    return list(zip(points[:-1], points[1:]))


def transcribe(waves, language):
    if not waves:
        return []
    model = recognizer(language)
    records = []
    for offset in range(0, len(waves), 6):
        streams = [model.create_stream() for _ in waves[offset:offset + 6]]
        for stream, wave in zip(streams, waves[offset:offset + 6]):
            stream.accept_waveform(RATE, np.ascontiguousarray(wave, dtype=np.float32))
        model.decode_streams(streams)
        for stream in streams:
            r = stream.result
            text = re.sub(r"<\|.*?\|>", "", r.text).strip()
            lang = re.sub(r"[^A-Za-z]", "", str(getattr(r, "lang", ""))).lower()
            records.append({"text": text, "language": lang or language,
                            "event": str(getattr(r, "event", ""))})
    return records


def analyse(wave, language="auto", turns=None):
    from_upload = turns is None
    turns = upload_turns(wave) if from_upload else turns
    # Remap arbitrary diarizer labels into display order.
    labels = {}
    edits = []
    samples = []
    cap = len(wave) / RATE
    for a, b, s in turns:
        a, b = max(0.0, a), min(cap, b)
        if b - a < .48:
            continue
        label = labels.setdefault(s, len(labels) + 1)
        for start, end in limit_duration(wave, a, b):
            sample = wave[round(start * RATE):round(end * RATE)]
            if len(sample) < RATE * .48:
                continue
            overlap = sum(max(0, min(end, e) - max(start, st))
                          for st, e, who in turns if who != s)
            samples.append(sample)
            edits.append({"start": round(start, 3), "end": round(end, 3), "cluster": label,
                          "overlap": round(min(1.0, overlap / (end - start)), 3),
                          "rms": round(float(np.sqrt(np.mean(sample ** 2))), 5)})
    for entry, speech in zip(edits, transcribe(samples, language)):
        entry.update(speech)
    return [e for e in edits if e["text"]] if from_upload else edits
