"""Local paths and editorial sampling windows for See Her Studio."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "weights"
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
CLIPS = DATA / "clips"
JOBS = DATA / "jobs"
DEMO = ROOT.parent / "docs" / "media" / "original.mp4"
PORT = int(os.getenv("SEE_HER_PORT", "8765"))
FILMS = {
    "goddess": {"name": "神女", "year": 1934, "role": "阮嫂", "palette": "mono",
        "language": None, "look_seconds": [354, 1190, 2710, 4130],
        "sources": []},
    "spring": {"name": "小城之春", "year": 1948, "role": "玉纹", "palette": "mono",
        "language": "zh", "look_seconds": [1051, 3147, 4040],
        "sources": [],
        "windows": [[60, 28], [94, 30], [120, 30], [350, 30], [1032, 24],
                    [1999, 26], [3143, 30], [3701, 25], [4500, 25], [5310, 29]]},
    "river": {"name": "一江春水向东流", "year": 1947, "role": "素芬", "palette": "mono",
        "language": "zh", "look_seconds": [812, 3191, 4980, 5230],
        "sources": [],
        "windows": [[[85, 27], [220, 27], [465, 27], [1165, 26], [2580, 27], [4550, 27]],
                    [[120, 28], [1520, 26], [3190, 30], [4165, 30], [4760, 40],
                     [4930, 35], [5130, 35], [5210, 35], [5295, 33]]]},
    "lantern": {"name": "大红灯笼高高挂", "year": 1991, "role": "颂莲", "palette": "color",
        "language": "zh", "look_seconds": [600, 1670, 3700, 5990],
        "sources": [],
        "windows": [[35, 32], [650, 30], [1340, 30], [3010, 30],
                                   [4170, 30], [5670, 30], [6000, 30], [6960, 30]]},
    "mood": {"name": "花样年华", "year": 2000, "role": "苏丽珍", "palette": "color",
        "language": "yue", "look_seconds": [518, 1360, 2840, 3750, 4560],
        "sources": [],
        "windows": [[60, 30], [260, 28], [534, 28], [985, 30], [1315, 30], [1810, 29],
                    [2145, 29], [2600, 31], [3000, 28], [3530, 31], [4020, 30],
                    [4475, 28], [4960, 32], [5220, 27]]},
}
overrides = ROOT / "sources.local.json"
if overrides.exists():
    for film_id, paths in json.loads(overrides.read_text()).items():
        FILMS[film_id]["sources"] = [Path(p).expanduser() for p in paths]
