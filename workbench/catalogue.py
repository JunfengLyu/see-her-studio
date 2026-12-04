"""Time-grouped film speech catalogue. Cluster labels are reviewable candidates."""
import argparse
from collections import Counter
from itertools import islice
import json
import time

import numpy as np
import soundfile as sf

from settings import CORPUS, CLIPS, DATA, FILMS
from speech import RATE, analyse, identify_turns


def spots(film_id, all_windows):
    film = FILMS[film_id]
    for part, _ in enumerate(film["sources"], 1):
        file = CORPUS / f"{film_id}_{part}" / "asr_16k.wav"
        if not file.is_file():
            continue
        with sf.SoundFile(file) as source:
            windows = film["windows"][part - 1] if film_id == "river" else film["windows"]
            if all_windows:
                windows = [(i, 48) for i in range(0, len(source) // RATE, 48)]
            for a, n in windows:
                if a * RATE >= len(source):
                    continue
                source.seek(a * RATE)
                data = source.read(n * RATE, dtype="float32")
                if len(data) >= RATE:
                    yield part, a, data


def label_film(film_id, all_windows=False):
    started = time.monotonic()
    film = FILMS[film_id]
    if not film["language"]:
        return {"film": film_id, "scope": "silent", "segments": []}
    windows = iter(spots(film_id, all_windows))
    if all_windows:
        # Limit memory for a full film. Cluster numbers are local to each batch.
        batches = iter(lambda: list(islice(windows, 12)), [])
    else:
        batches = [list(windows)]
    output = []
    seconds_processed = 0
    folder = CLIPS / (f"{film_id}_full" if all_windows else film_id)
    folder.mkdir(parents=True, exist_ok=True)
    for k, batch in enumerate(batches):
        if not batch:
            continue
        guarded = []
        offsets = []
        pos = 0
        for part, film_start, wave in batch:
            seconds_processed += len(wave) / RATE
            offsets.append((pos / RATE, (pos + len(wave)) / RATE, part, film_start))
            guarded.extend([wave, np.zeros(RATE, dtype=np.float32)])
            pos += len(wave) + RATE
        signal = np.concatenate(guarded)
        turns = identify_turns(signal)
        # Clip turns to one source window, including at a synthetic join.
        bounded = [(max(a, lo), min(b, hi), group)
                   for a, b, group in turns for lo, hi, *_ in offsets
                   if min(b, hi) - max(a, lo) >= .48]
        entries = analyse(signal, film["language"], bounded)
        for entry in entries:
            point = (entry["start"] + entry["end"]) / 2
            for lo, hi, part, start in offsets:
                if lo <= point <= hi:
                    break
            else:
                continue
            excerpt = signal[round(entry["start"] * RATE):round(entry["end"] * RATE)]
            ident = f"{film_id}_{part}_{round((start + entry['start'] - lo) * 1000):07d}"
            path = folder / f"{ident}.wav"
            sf.write(path, excerpt, RATE)
            entry.update({"id": ident, "film": film_id, "part": part,
                          "start": round(start + entry["start"] - lo, 3),
                          "end": round(start + entry["end"] - lo, 3),
                          "window": f"{film_id}_{part}_{start}",
                          "cluster": entry["cluster"] + 100 * k,
                          "path": str(path.relative_to(DATA)), "character": None,
                          "label_status": "cluster_only"})
            output.append(entry)
        print(f"{film_id}: batch {k + 1}, {seconds_processed/60:.1f} min, {len(output)} regions",
              flush=True)
    if not seconds_processed:
        return {"film": film_id, "scope": "awaiting source", "segments": []}
    counts = Counter(s["cluster"] for s in output if s["text"])
    return {"film": film_id, "scope": "all windows" if all_windows else "sampled",
            "minutes_processed": seconds_processed / 60,
            "language_hint": film["language"], "clusters": dict(counts),
            "seconds": time.monotonic() - started, "segments": output}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("films", nargs="*", default=list(FILMS))
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    for key in args.films:
        result = label_film(key, args.full)
        out = DATA / f"catalogue_{key}{'_full' if args.full else ''}.json"
        staged = out.with_suffix(".tmp")
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        staged.replace(out)


if __name__ == "__main__":
    main()
