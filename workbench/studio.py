"""Local browser workspace for See Her Studio."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
from threading import RLock
import time
from uuid import uuid4

from flask import Flask, jsonify, request, send_file, send_from_directory

from media import audio_array, video_info
from settings import DATA, DEMO, JOBS, PORT, ROOT, FILMS
from roles import ROLE_DIR, role_status, selection
from speech import LANGUAGES, analyse
from voice import FULL_STUDENT_FILE, STUDENT_FILE

app = Flask(__name__, static_folder="static")
PAGE = ROOT.parent / "docs"
app.config["MAX_CONTENT_LENGTH"] = 768 * 1024**2
worker = ThreadPoolExecutor(max_workers=1)
lock = RLock()
JOBS.mkdir(parents=True, exist_ok=True)
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"}
UUID = re.compile(r"[a-f0-9]{32}")


def folder(job_id):
    if not UUID.fullmatch(job_id):
        return None
    path = JOBS / job_id
    return path if (path / "state.json").is_file() else None


def read_state(path):
    return json.loads((path/"state.json").read_text())


def state(path, **changes):
    with lock:
        value = read_state(path) if (path/"state.json").exists() else {}
        value.update(changes)
        pending = path/"state.tmp"
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        pending.replace(path/"state.json")
        return value


def update(path, progress, phase=None):
    changed = {"progress": round(float(progress), 3)}
    if phase:
        changed["phase"] = phase
    state(path, **changed)


def analysis_job(path, source, language):
    try:
        update(path, .1, "正在提取音轨")
        wave = audio_array(source, timeline=True)[:, 0]
        update(path, .32, "正在区分说话人和转写台词")
        rows = analyse(wave, language)
        for n, segment in enumerate(rows, 1):
            segment["id"] = str(n)
        empty = "没有识别出清晰的对白，可以重新选择语言，或上传对白更清晰的片段。" if not rows else ""
        state(path, status="ready", progress=1., phase="", rows=rows, error=empty)
    except Exception as exc:
        app.logger.exception("Analysis failed")
        state(path, status="error", phase="", error=str(exc) or "台词识别失败。")


def render_job(path, source, mode, edits, options):
    dest = path/"matched.mp4"
    try:
        began = time.monotonic()
        update(path, .04, "正在准备素材")
        if mode == "voice":
            from audio_edit import render_audio
            result = render_audio(source, dest, edits, options,
                                  lambda p: update(path, p, "正在替换所选对白"))
        else:
            from picture import picture_render
            n = picture_render(source, dest, options["film"], options["strength"],
                               lambda p: update(path, p, "正在对齐画面"))
            result = {"frames": n}
        state(path, status="done", phase="", progress=1., output=True,
              result=result, seconds=time.monotonic()-began, error="")
    except Exception as exc:
        app.logger.exception("Render failed")
        state(path, status="ready", phase="", progress=1., output=False,
              error=str(exc) or "生成失败。")


@app.get("/")
def index():
    page = PAGE / "index.html"
    if not page.is_file():
        return app.send_static_file("index.html")
    return page.read_text(encoding="utf-8").replace('data-runtime="static"', 'data-runtime="local"', 1)


@app.get("/app.js")
@app.get("/style.css")
def workbench_asset():
    return send_from_directory(PAGE, request.path[1:])


@app.get("/media/<path:name>")
def workbench_media(name):
    return send_from_directory(PAGE / "media", name)


@app.get("/api/library")
def library():
    return jsonify(roles=role_status(), student_ready=STUDENT_FILE.is_file(),
                   full_student_ready=FULL_STUDENT_FILE.is_file(),
                   demo_ready=DEMO.is_file())


@app.get("/api/catalogue/<film>")
def catalogue(film):
    if film not in FILMS:
        return jsonify(error="未找到影片。"), 404
    full = request.args.get("scope") == "full"
    path = DATA / f"catalogue_{film}{'_full' if full else ''}.json"
    if full and not path.is_file():
        return jsonify(error="这部影片的全片标注尚未生成。"), 404
    record = json.loads(path.read_text()) if path.is_file() else {"segments": []}
    anchors = selection().get(film, {}).get("anchors", [])
    for row in record["segments"]:
        matches = [a for a in anchors if row["part"] == a["part"] and
                   min(row["end"], a["end"])-max(row["start"], a["start"]) >= .55]
        if matches:
            row["character"] = FILMS[film]["role"]
            row["label_status"] = "reviewed_anchor"
        row.pop("path", None)
    return jsonify(record)


@app.get("/api/reference/<film>")
def audio_reference(film):
    path = ROLE_DIR / f"{film}.wav"
    if film not in FILMS or not path.is_file():
        return jsonify(error="该角色暂无可试听的参考。"), 404
    return send_file(path, mimetype="audio/wav", conditional=True)


@app.post("/api/jobs")
def create():
    mode, language = request.form.get("mode"), request.form.get("language", "auto")
    if mode not in ("voice", "look") or language not in LANGUAGES:
        return jsonify(error="处理类型或语言无效。"), 400
    demo = request.form.get("demo") == "1" and DEMO.is_file()
    attachment = request.files.get("file")
    if not demo and (not attachment or not attachment.filename):
        return jsonify(error="请先选择一个视频片段。"), 400
    name = "窗边独白.mp4" if demo else Path(attachment.filename).name
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_SUFFIXES:
        return jsonify(error="请选择 MP4、MOV、MKV、WebM 或其他受支持的视频文件。"), 400
    job = uuid4().hex
    path = JOBS/job
    path.mkdir()
    source = path / ("source"+ext)
    if demo:
        shutil.copyfile(DEMO, source)
    else:
        attachment.save(source)
    try:
        info = video_info(source)
        if not 0 < info["duration"] <= 600:
            raise ValueError("片段须短于 10 分钟，并包含可读取的时间信息。")
        if mode == "voice" and not info["audio"]:
            raise ValueError("这个片段没有音轨。")
    except Exception as exc:
        shutil.rmtree(path)
        return jsonify(error=str(exc) or "无法读取该视频。"), 400
    value = state(path, id=job, mode=mode, name=name, source=source.name, info=info,
                  language=language, status="working" if mode == "voice" else "ready",
                  progress=.03 if mode == "voice" else 1.,
                  phase="正在读取视频" if mode == "voice" else "", rows=[], error="",
                  output=False)
    if mode == "voice":
        worker.submit(analysis_job, path, source, language)
    return jsonify(value), 202


@app.get("/api/jobs/<job>")
def status(job):
    path = folder(job)
    return jsonify(read_state(path)) if path else (jsonify(error="找不到该片段。"), 404)


@app.post("/api/jobs/<job>/analyse")
def reanalyse(job):
    path = folder(job)
    if not path:
        return jsonify(error="找不到该片段。"), 404
    body = request.get_json(silent=True) or {}
    language = body.get("language", "auto")
    if language not in LANGUAGES:
        return jsonify(error="语言无效。"), 400
    with lock:
        current = read_state(path)
        if current["mode"] != "voice" or current["status"] in ("working", "rendering"):
            return jsonify(error="请等待当前处理。"), 409
        value = state(path, language=language, status="working", progress=.02, error="",
                      output=False, phase="正在重新识别")
        worker.submit(analysis_job, path, path/current["source"], language)
    return jsonify(value), 202


@app.post("/api/jobs/<job>/render")
def render(job):
    path = folder(job)
    if not path:
        return jsonify(error="找不到该片段。"), 404
    body = request.get_json(silent=True) or {}
    with lock:
        current = read_state(path)
        if current["status"] not in ("ready", "done"):
            return jsonify(error="请等待当前处理完成。"), 409
        mode = current["mode"]
        edits = []
        options = {}
        if mode == "voice":
            choices = body.get("edits")
            if not isinstance(choices, dict) or not choices:
                return jsonify(error="请至少为一条台词选择目标角色。"), 400
            rows = {r["id"]: r for r in current["rows"]}
            available = {r["id"] for r in role_status() if r["voice_ready"]}
            for key, role in choices.items():
                if key not in rows or not isinstance(role, str) or role not in available:
                    return jsonify(error="选中的角色或台词不可用。"), 400
                if rows[key]["overlap"] > .2:
                    return jsonify(error="选中的区间包含重叠对白，请先选择单人台词。"), 400
                edits.append(dict(rows[key], role=role))
            student = body.get("student", False)
            if student not in (False, True, "full"):
                return jsonify(error="生成方式无效。"), 400
            student_file = FULL_STUDENT_FILE if student == "full" else STUDENT_FILE
            if student and not student_file.is_file():
                return jsonify(error="蒸馏学生权重还未就绪。"), 400
            options = {"student": student, "channel": .48 if body.get("channel") else 0}
        else:
            film = body.get("film")
            available = {r["id"] for r in role_status() if r["look_ready"]}
            if not isinstance(film, str) or film not in available:
                return jsonify(error="请选择已准备好参考画面的影片。"), 400
            try:
                strength = float(body.get("strength", .65))
                if not 0 <= strength <= 1:
                    raise ValueError()
            except (ValueError, TypeError):
                return jsonify(error="画面匹配强度无效。"), 400
            options = {"film":film, "strength":strength}
        value = state(path, status="rendering", progress=.02, phase="等待处理",
                      error="", output=False)
        worker.submit(render_job, path, path/current["source"], mode, edits, options)
    return jsonify(value), 202


@app.get("/api/jobs/<job>/input")
def input_media(job):
    path = folder(job)
    if not path:
        return jsonify(error="找不到该片段。"), 404
    return send_file(path/read_state(path)["source"], conditional=True)


@app.get("/api/jobs/<job>/output")
def output_media(job):
    path = folder(job)
    if not path or not read_state(path)["output"] or not (path/"matched.mp4").is_file():
        return jsonify(error="结果还未生成。"), 404
    value = read_state(path)
    label = "声音吻合" if value["mode"] == "voice" else "画面吻合"
    return send_file(path/"matched.mp4", download_name=f"{Path(value['name']).stem}_{label}.mp4",
                     conditional=True, as_attachment=request.args.get("download") == "1")


@app.errorhandler(413)
def file_too_large(_):
    return jsonify(error="文件超过 768 MB，请上传较短片段。"), 413


if __name__ == "__main__":
    print(f"看见她们工作台 http://127.0.0.1:{PORT}", flush=True)
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
