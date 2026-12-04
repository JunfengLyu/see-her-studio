"""Build named reference banks from explicitly reviewed time intervals."""
import json
from functools import lru_cache

import numpy as np
import soundfile as sf
import torch
from scipy import signal, ndimage

from settings import ROOT, DATA, CORPUS, FILMS
from voice import converter, robust_consensus

ROLE_DIR = DATA / "roles"


def selection():
    path = ROOT / "role_references.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def role_status():
    bank = selection()
    return [{"id": key, "film": f["name"], "label": f["role"], "profile": f["palette"],
             "year": f["year"], "language": f["language"] or "silent",
             "look_ready": (DATA / "looks" / f"{key}.json").is_file(),
             "voice_ready": (ROLE_DIR / f"{key}.pt").is_file(),
             "reference_count": len(bank.get(key, {}).get("anchors", [])),
             "reference_status": bank.get(key, {}).get("status", ""),
             "still": f"/static/stills/{key}.jpg" if (ROOT/"static"/"stills"/f"{key}.jpg").is_file() else None}
            for key, f in FILMS.items()]


def spectrum(x, rate=16000):
    f, _, s = signal.stft(x, rate, nperseg=512, noverlap=384, boundary=None)
    p = np.abs(s) ** 2 + 1e-9
    active = p.mean(axis=0) > np.quantile(p.mean(axis=0), .35)
    power = p[:, active].mean(1) if active.any() else p.mean(1)
    return f, ndimage.gaussian_filter1d(power, 2)


@lru_cache(maxsize=5)
def reference(film):
    return torch.load(ROLE_DIR / f"{film}.pt", map_location="cpu", weights_only=True)


def build():
    ROLE_DIR.mkdir(parents=True, exist_ok=True)
    for film, group in selection().items():
        if not group["anchors"]:
            continue
        model = converter()
        vectors, powers, examples = [], [], []
        for a in group["anchors"]:
            with sf.SoundFile(CORPUS / f"{film}_{a['part']}" / "asr_16k.wav") as source:
                source.seek(round(a["start"] * source.samplerate))
                wave = source.read(round((a["end"]-a["start"]) * source.samplerate),
                                   dtype="float32")
                sr = source.samplerate
            if len(wave) < sr * .65:
                raise ValueError(f"{film} 的角色样本太短")
            wave = wave * min(3, .07 / (float(np.sqrt(np.mean(wave ** 2))) + 1e-8))
            vectors.append(model.speaker(wave, sr))
            freq, power = spectrum(wave)
            norm = max(power[(freq > 250) & (freq < 2800)].mean(), 1e-8)
            powers.append(power / norm)
            examples.append(wave)
        profile = torch.tensor(np.median(powers, axis=0), dtype=torch.float32)
        torch.save({"speaker": robust_consensus(vectors), "power": profile,
                    "rate": 16000, "film": film, "role": FILMS[film]["role"]},
                   ROLE_DIR / f"{film}.pt")
        waveform = np.concatenate([np.r_[x, np.zeros(2400, np.float32)] for x in examples])
        sf.write(ROLE_DIR / f"{film}.wav", waveform, 16000)
        print(f"{film}: {len(vectors)} reviewed reference intervals", flush=True)


if __name__ == "__main__":
    build()
