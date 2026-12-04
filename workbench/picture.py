"""Content-preserving reference appearance profiles and native-frame rendering."""
import json
import subprocess

import av
import cv2
import numpy as np

from media import ffmpeg, video_info
from settings import DATA, FILMS, ROOT

Q = np.linspace(.04, .96, 17)
GRID = np.linspace(0, 1, 17)
PROFILE_DIR = DATA / "looks"
REFERENCE_STILLS = ROOT / "static" / "stills"


def capture(path, seconds, width=576):
    filters = ["bwdif=mode=send_frame:deint=interlaced",
               f"scale={width}:trunc(ow/dar/2)*2", "setsar=1"]
    raw = ffmpeg("-ss", seconds, "-i", path, "-frames:v", 1, "-vf", ",".join(filters),
                 "-c:v", "png", "-f", "image2pipe", "pipe:1", stdout=subprocess.PIPE)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("参考帧读取失败")
    return image


def labs(frame):
    return cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def grain_fit(frames):
    patches, powers, levels, amplitudes = [], [], [], []
    for frame in frames:
        lum = labs(frame)[..., 0] / 100
        low = cv2.GaussianBlur(lum, (0, 0), 1.6)
        hp = lum - cv2.GaussianBlur(lum, (0, 0), .9)
        for a in range(0, len(lum)-31, 24):
            for b in range(0, lum.shape[1]-31, 24):
                l = low[a:a+32, b:b+32]
                h = hp[a:a+32, b:b+32]
                mu = float(l.mean())
                if .04 < mu < .93:
                    sigma = float(np.median(np.abs(h - np.median(h))) / .67449)
                    patches.append((float(l.std()), mu, sigma, h.copy()))
    patches.sort(key=lambda t: t[0])
    window = np.hanning(32)
    window = window[:, None] * window[None, :]
    for _, level, sigma, patch in patches[:max(15, len(patches)//4)]:
        powers.append(np.abs(np.fft.rfft2((patch-patch.mean())*window))**2)
        levels.append(level)
        amplitudes.append(sigma)
    if not levels:
        return [0.002] * 9, 0.9, 0
    observed = np.array(amplitudes)
    levels = np.array(levels)
    bins = [np.median(observed[np.abs(levels - u) < .17])
            if (np.abs(levels-u) < .17).any() else np.median(observed)
            for u in np.linspace(0, 1, 9)]
    rows, cols = np.fft.fftfreq(32), np.fft.rfftfreq(32)
    freq = np.sqrt(rows[:, None]**2 + cols[None]**2)
    power = np.mean(powers, axis=0)
    nyquist_fraction = float(power[freq > .28].sum() / max(power.sum(), 1e-8))
    blur = float(np.clip(.98 - nyquist_fraction, .58, 1.0))
    return np.clip(bins, .0012, .010).tolist(), blur, len(levels)


def fit_all():
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_STILLS.mkdir(parents=True, exist_ok=True)
    for key, film in FILMS.items():
        paths = [p for p in film["sources"] if p.is_file()]
        if not paths:
            continue
        path = paths[-1]
        duration = video_info(path)["duration"]
        seconds = [t for t in film["look_seconds"] if t < duration - 1]
        frames = [capture(path, t) for t in seconds]
        if not frames:
            continue
        profiles = []
        for t, frame in zip(seconds, frames):
            lab = labs(frame)
            chroma = lab[..., 1:].reshape(-1, 2)
            lum = lab[..., 0] / 100
            center = np.quantile(chroma, .5, axis=0)
            spread = np.quantile(chroma, .85, axis=0) - np.quantile(chroma, .15, axis=0)
            profiles.append({"seconds": t, "tone": np.quantile(lum, Q).tolist(),
                             "chroma_center": center.tolist(), "chroma_spread": spread.tolist()})
        grain, grain_scale, count = grain_fit(frames)
        # A title card can be a poor thumbnail; use the most spatially varied shot.
        quality = [float(np.std(f)) + .1 * float(np.mean(f)) for f in frames]
        thumb = frames[int(np.argmax(quality))]
        cv2.imwrite(str(REFERENCE_STILLS / f"{key}.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 91])
        record = {"film": key, "palette": film["palette"], "scenes": profiles,
                  "grain": grain, "grain_scale": grain_scale,
                  "grain_fit_patches": count, "reference_height": int(frames[0].shape[0])}
        (PROFILE_DIR / f"{key}.json").write_text(json.dumps(record, indent=2))
        print(f"{key}: {len(frames)} references, {count} grain patches", flush=True)


def guided(image, radius):
    def mean(x):
        return cv2.boxFilter(x, -1, (radius * 2 + 1, radius * 2 + 1),
                             borderType=cv2.BORDER_REFLECT)
    average = mean(image)
    var = mean(image * image) - average * average
    a = var / (var + .0025)
    return mean(a) * image + mean(average * (1 - a))


def shot_stats(frame):
    lab = labs(frame)
    return np.quantile(lab[..., 0] / 100, Q), lab[..., 1:].reshape(-1, 2)


def decide_condition(profile, frame):
    # Work on a downsampled diagnostic copy; apply the parameters at native resolution.
    preview = cv2.resize(frame, (384, max(2, round(frame.shape[0]*384/frame.shape[1]))),
                         interpolation=cv2.INTER_AREA)
    q, chroma = shot_stats(preview)
    candidates = np.array([s["tone"] for s in profile["scenes"]])
    distance = np.mean(np.abs(candidates - q[None]), axis=1)
    weights = np.exp(-(distance - distance.min()) / .045)
    weights /= weights.sum()
    target_tone = weights @ candidates
    delta = .14 * np.tanh((target_tone - q) / .14)
    # A smoothed monotone piecewise-linear map, with anchored endpoints.
    x, inds = np.unique(np.r_[0., q, 1.], return_index=True)
    mapped = np.maximum.accumulate(np.r_[0., np.clip(q + delta, .001, .999), 1.][inds])
    mapped[0], mapped[-1] = 0, 1
    dst_center = weights @ np.array([s["chroma_center"] for s in profile["scenes"]])
    dst_spread = weights @ np.array([s["chroma_spread"] for s in profile["scenes"]])
    center = np.median(chroma, axis=0)
    spread = np.quantile(chroma, .85, axis=0) - np.quantile(chroma, .15, axis=0)
    shift = np.clip(dst_center-center, -7, 7)
    gain = np.clip(dst_spread/np.maximum(spread, 3), .73, 1.30)
    if max(spread) < 3:
        # A monochrome source contains no material-specific colour signal.
        gain, shift = np.ones(2), np.zeros(2)
    return x, mapped, center, gain, shift


def match_frame(frame, profile, condition, strength, rng):
    lab = labs(frame)
    lum = lab[..., 0] / 100
    h = frame.shape[0]
    base = guided(lum, max(6, round(24*h/720)))
    x, y, center, gain, shift = condition
    mapped = np.interp(base, x, y).astype(np.float32)
    out = lum + strength * (mapped - base)
    noise = rng.standard_normal(out.shape, dtype=np.float32)
    blur = max(.45, profile["grain_scale"] * h / profile["reference_height"])
    low = cv2.GaussianBlur(noise, (0, 0), blur)
    noise = noise - .65 * low
    noise /= noise.std() + 1e-6
    amp = np.interp(out, np.linspace(0, 1, 9), profile["grain"]).astype(np.float32)
    envelope = np.clip(np.minimum(out/.045, (1-out)/.045), 0, 1)
    lab[..., 0] = 100 * np.clip(out + strength * noise * amp * envelope, 0, 1)
    if profile["palette"] == "mono":
        lab[..., 1:] = 0
    else:
        color = lab[..., 1:]
        color += (strength * ((color - center) * (gain - 1) + shift)).astype(np.float32)
    return np.uint8(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255 + .5, 0, 255))


def picture_render(source, dest, film_id, strength=.68, progress=None):
    path = PROFILE_DIR / f"{film_id}.json"
    if not path.is_file():
        raise ValueError("该影片的画面参考还没准备好。")
    profile = json.loads(path.read_text())
    rng = np.random.default_rng(20261204)
    count = 0
    temp = dest.with_name("pictures-only.mp4")
    with av.open(str(source)) as incoming, av.open(str(temp), "w") as outgoing:
        iv = incoming.streams.video[0]
        rate = iv.average_rate or iv.base_rate or 24
        ov = outgoing.add_stream("libx264", rate=rate)
        ov.width, ov.height = iv.width, iv.height
        ov.pix_fmt = "yuv420p" if iv.width % 2 == iv.height % 2 == 0 else "yuv444p"
        ov.options = {"crf":"15", "preset":"fast", "tune":"grain"}
        ov.time_base = iv.time_base
        ov.codec_context.time_base = iv.time_base
        if iv.sample_aspect_ratio:
            ov.codec_context.sample_aspect_ratio = iv.sample_aspect_ratio
        first, previous, condition = None, None, None
        neutral_chroma = None
        length = video_info(source)["duration"]
        for frame in incoming.decode(iv):
            image = frame.to_ndarray(format="bgr24")
            miniature = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if previous is None or float(np.abs(miniature - previous).mean()) > 34:
                condition = decide_condition(profile, image)
            previous = miniature
            output = av.VideoFrame.from_ndarray(match_frame(image, profile, condition, strength, rng),
                                               format="bgr24")
            if profile["palette"] == "mono":
                output = output.reformat(format=ov.pix_fmt)
                if neutral_chroma is None:
                    neutral_chroma = [b"\x80" * p.buffer_size for p in output.planes[1:]]
                for plane, values in zip(output.planes[1:], neutral_chroma):
                    plane.update(values)
            if first is None:
                first = frame.pts if frame.pts is not None else 0
                matrix = next((value for kind, value in frame.side_data.items()
                               if kind.name == "DISPLAYMATRIX"), None)
                if matrix is not None:
                    ov.set_display_matrix(np.frombuffer(matrix, dtype=np.int32).tolist())
            output.pts = frame.pts if frame.pts is not None else first + round(count / float(rate) / float(iv.time_base))
            output.time_base = iv.time_base
            for packet in ov.encode(output):
                outgoing.mux(packet)
            count += 1
            if progress and count % 16 == 0:
                progress(min(.97, float((output.pts - first) * output.time_base) / max(length, .01)))
        for packet in ov.encode(None):
            outgoing.mux(packet)
    mux = ["-copyts", "-i", temp, "-i", source, "-map", "0:v:0", "-map", "1:a:0?",
           "-avoid_negative_ts", "disabled"]
    try:
        ffmpeg(*mux, "-c", "copy", "-movflags", "+faststart", dest)
    except RuntimeError:
        ffmpeg(*mux, "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
               "-movflags", "+faststart", dest)
    temp.unlink(missing_ok=True)
    return count


if __name__ == "__main__":
    fit_all()
