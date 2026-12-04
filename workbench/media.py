"""Decode with FFmpeg and retain frame presentation times when encoding."""
from fractions import Fraction
import subprocess

import av
import imageio_ffmpeg
import numpy as np
from scipy.signal import resample_poly

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg(*args, stdout=None):
    command = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    result = subprocess.run(command + list(map(str, args)), stdout=stdout,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip()[-1500:])
    return result.stdout


def changed_rate(x, source, target):
    if source == target:
        return np.asarray(x, dtype=np.float32)
    ratio = Fraction(target, source)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)


def samples_exact(wave, count):
    deficit = count - len(wave)
    if deficit > 0:
        pads = [(0, deficit)] + [(0, 0)] * (wave.ndim - 1)
        return np.pad(wave, pads)
    return wave[:count]


def video_info(path):
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError("请选择含视频画面的文件。")
        v = c.streams.video[0]
        duration = c.duration / av.time_base if c.duration else 0
        if not duration and v.duration is not None:
            duration = float(v.duration * v.time_base)
        fps = float(v.average_rate or v.base_rate or 24)
        audio = c.streams.audio[0] if c.streams.audio else None
        return {"width": v.width, "height": v.height, "duration": duration,
                "fps": fps, "audio": bool(audio), "channels": audio.channels if audio else 0}


def audio_array(path, sr=16000, channels=1, start=None, duration=None, timeline=False):
    args = ["-ss", start] if start is not None else []
    args += ["-i", path, "-map", "0:a:0", "-vn"]
    if duration is not None:
        args += ["-t", duration]
    if timeline:
        args += ["-af", "aresample=async=1:first_pts=0"]
    args += ["-ac", channels, "-ar", sr, "-f", "f32le", "pipe:1"]
    return np.frombuffer(ffmpeg(*args, stdout=subprocess.PIPE), dtype="<f4").reshape(-1, channels).copy()
