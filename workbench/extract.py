"""Extract an archival audio copy and a 16 kHz analysis track for each sound film."""
from concurrent.futures import ThreadPoolExecutor
import json

import soundfile as sf

from media import ffmpeg, video_info
from settings import CORPUS, FILMS


def extract(task):
    film_id, part, path = task
    out = CORPUS / f"{film_id}_{part}"
    out.mkdir(parents=True, exist_ok=True)
    size = path.stat().st_size
    modified = path.stat().st_mtime_ns
    info = {"film": film_id, "part": part, "source": str(path),
            "source_size": size, "source_mtime_ns": modified, **video_info(path)}
    manifest = out / "source.json"
    previous = json.loads(manifest.read_text()) if manifest.is_file() else {}
    refresh = any(previous.get(k) != info[k] for k in ("source", "source_size", "source_mtime_ns"))
    if info["audio"] and FILMS[film_id]["language"]:
        master, analysis = out / "source.mka", out / "asr_16k.wav"
        if refresh or not master.exists():
            pending = master.with_name("pending.mka")
            ffmpeg("-i", path, "-map", "0:a:0", "-c:a", "copy", pending)
            pending.replace(master)
        if refresh or not analysis.exists():
            pending = analysis.with_name("pending.wav")
            ffmpeg("-i", path, "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
                   "-ac", 1, "-ar", 16000, "-c:a", "pcm_s16le", pending)
            pending.replace(analysis)
        info["analysis_samples"] = sf.info(analysis).frames
        info["analysis_rate"] = 16000
    manifest.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(f"{film_id} part {part}: {info.get('analysis_samples', 0)} audio samples", flush=True)
    return info


if __name__ == "__main__":
    jobs = [(film_id, i, path) for film_id, film in FILMS.items()
            for i, path in enumerate(film["sources"], 1) if path.is_file()]
    if not jobs:
        raise SystemExit("请在 sources.local.json 中配置可读的母片路径。")
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(extract, jobs))
    (CORPUS / "sources.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
