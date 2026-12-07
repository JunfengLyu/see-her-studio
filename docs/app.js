const $ = id => document.getElementById(id);
const isLocal = document.documentElement.dataset.runtime === "local";
const roles = {spring:["玉纹","yuwen"], river:["素芬","sufen"], lantern:["颂莲","songlian"], mood:["苏丽珍","sulizhen"]};
const sampleLines = [
  {id:"1", text:"一天一天的过。", start:5.971, end:7.196, cluster:1, language:"zh", overlap:0},
  {id:"2", text:"我却不知道在等什么。", start:8.873, end:10.588, cluster:1, language:"zh", overlap:0}
];
const sourceVideo = $("input-video");
const resultVideo = $("result-video");
const voicePreview = $("voice-preview");
const roleReference = $("role-reference-audio");
const cards = [...document.querySelectorAll("[data-role]")];
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
const state = {
  mode:"voice", language:"zh", file:null, demo:false, objectUrl:null, sourceUrl:null,
  job:null, library:null, rows:[], active:null, role:"spring", assignments:{},
  pending:false, voiceAction:false, result:null, compare:"output", voiceProject:null, previewUrl:null
};
let stopTime = null;
let previewRange = null;

function pressed(button, on) {
  button.classList.toggle("selected", on);
  button.setAttribute("aria-pressed", String(on));
}

function notice(message = "") {
  for (const [id,visible] of [["feedback",!state.voiceAction],["voice-status",state.voiceAction]]) {
    $(id).textContent = visible ? message : "";
    $(id).hidden = !visible || !message;
  }
}

function formatTime(seconds) {
  const m = String(Math.floor(seconds / 60)).padStart(2,"0");
  const s = (seconds % 60).toFixed(1).padStart(4,"0");
  return m + ":" + s;
}

function displayInput(url, name = "") {
  state.sourceUrl = url;
  $("pick-file").hidden = !!url;
  $("input-preview").hidden = !url;
  $("file-name").textContent = name;
  if (url && sourceVideo.getAttribute("src") !== url) sourceVideo.src = url;
}

function activeRow() {
  return state.rows.find(row => row.id === state.active);
}

function roleReady(id) {
  return !isLocal || !!state.library?.find(r => r.id === id)?.voice_ready;
}

function usesAssignments() {
  return isLocal || !state.demo;
}

function lineRole(row) {
  if (!row || row.overlap > .2) return null;
  return usesAssignments() ? state.assignments[row.id] : state.role;
}

function updateLines() {
  const holder = $("lines");
  holder.replaceChildren();
  $("dialogue").hidden = state.mode !== "voice" || state.rows.length === 0;
  for (const row of state.rows) {
    const entry = document.createElement("button");
    entry.type = "button";
    entry.className = "line";
    entry.disabled = state.pending;
    const copy = document.createElement("span");
    copy.textContent = row.text;
    const detail = document.createElement("small");
    const details = [formatTime(row.start) + "–" + formatTime(row.end)];
    if (row.cluster) details.push("说话人 " + row.cluster);
    if (row.language === "yue") details.push("粤语");
    detail.textContent = details.join(" · ");
    copy.append(detail);
    const assigned = document.createElement("span");
    assigned.className = "assigned";
    assigned.textContent = row.overlap > .2 ? "多声重叠" : roles[state.assignments[row.id]]?.[0] || "";
    entry.append(copy, assigned);
    pressed(entry, row.id === state.active);
    entry.addEventListener("click", () => {
      if (state.active !== row.id) {
        clearPreview();
        if (state.demo && !isLocal) clearOutput();
      }
      state.active = row.id;
      if (state.assignments[row.id]) state.role = state.assignments[row.id];
      draw();
      holder.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
    });
    holder.append(entry);
  }
}

function setRows(rows) {
  state.rows = rows || [];
  const available = state.rows.filter(row => row.overlap <= .2);
  state.active = (state.demo && available[1] ? available[1] : available[0] || state.rows[0])?.id || null;
  state.assignments = {};
}

function draw() {
  const voice = state.mode === "voice";
  const row = activeRow();
  pressed($("voice-mode"), voice);
  pressed($("picture-mode"), !voice);
  $("voice-options").hidden = !voice;
  $("picture-options").hidden = voice;
  $("look-strength").hidden = !isLocal;
  for (const id of ["voice-mode","picture-mode","change-file","use-demo","pick-file","language","film","strength"]) {
    $(id).disabled = state.pending;
  }
  for (const card of cards) {
    pressed(card, card.dataset.role === lineRole(row));
    card.disabled = state.pending || !row || row.overlap > .2 || !roleReady(card.dataset.role);
  }
  const chosenEdit = Object.keys(state.assignments).length > 0;
  $("assign-note").hidden = !row || !!lineRole(row);
  $("assign-note").textContent = row?.overlap > .2
    ? "此处有多人同时说话，保留原声。"
    : "点选角色剧照，为当前台词指定音色。";
  $("retain-line").hidden = !usesAssignments() || !row || !lineRole(row);
  $("retain-line").disabled = state.pending;
  $("play-line").disabled = !row || state.pending;
  $("preview-voice").disabled = !lineRole(row) || state.pending;
  $("retry-asr").hidden = isLocal || state.mode !== "voice" || !state.file;
  $("retry-asr").disabled = state.pending;
  $("language-note").hidden = state.language !== "yue";
  $("language-note").textContent = isLocal
    ? "按粤语识别原台词，换声后复核转写。"
    : state.demo ? "内置试片为国语。选择自己的影片可识别粤语。"
      : "按粤语识别台词，保留粤语词句。";
  const hasInput = !!state.sourceUrl;
  const canRun = voice ? (usesAssignments() ? chosenEdit && (!isLocal || !!state.job) : !!lineRole(row))
    : isLocal ? !!state.job : state.demo;
  $("submit-row").hidden = !hasInput || (voice ? !state.rows.length : !isLocal && !state.demo);
  $("process").disabled = !canRun || state.pending;
  $("process").textContent = voice ? "生成换声影片" : isLocal ? "生成画面吻合影片" : "查看吻合结果";
  $("output").hidden = !state.result;
  updateLines();
}

function clearOutput() {
  const path = state.result?.path;
  state.result = null;
  resultVideo.pause();
  resultVideo.removeAttribute("src");
  resultVideo.load();
  if (path?.startsWith("blob:")) URL.revokeObjectURL(path);
}

function clearPreview() {
  previewRange = null;
  voicePreview.pause();
  voicePreview.removeAttribute("src");
  voicePreview.load();
  $("voice-listen").hidden = true;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
}

function resetJob() {
  state.job = null;
  state.voiceProject = null;
  setRows([]);
  clearPreview();
  clearOutput();
}

async function request(path, options) {
  const reply = await fetch(path, options);
  const body = await reply.json();
  if (!reply.ok) throw new Error(body.error || "本地工作台暂时无法处理该请求。");
  return body;
}

function jsonBody(body) {
  return {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)};
}

async function waitForJob(job) {
  while (job.status === "working" || job.status === "rendering") {
    notice((job.phase || "正在处理") + " · " + Math.round(job.progress * 100) + "%");
    await new Promise(resolve => setTimeout(resolve, 650));
    job = await request("api/jobs/" + job.id);
  }
  if (job.error) notice(job.error);
  else notice();
  return job;
}

async function task(fn, voiceAction = false) {
  if (state.pending) return;
  state.pending = true;
  state.voiceAction = voiceAction;
  draw();
  try { await fn(); }
  catch (error) { notice(error.message); }
  finally {
    state.pending = false;
    state.voiceAction = false;
    draw();
  }
}

async function uploadLocal() {
  const data = new FormData();
  data.set("mode", state.mode);
  data.set("language", state.language);
  if (state.demo) data.set("demo","1");
  else data.set("file", state.file);
  notice("正在读取影片");
  state.job = await waitForJob(await request("api/jobs", {method:"POST",body:data}));
  setRows(state.job.rows);
}

async function recognizeInBrowser() {
  setRows([]);
  clearPreview();
  clearOutput();
  draw();
  const version = new URL(import.meta.url).search;
  const {transcribeVideo} = await import("./browser-asr.js" + version);
  const rows = await transcribeVideo(state.file, state.language, notice);
  setRows(rows);
  notice(rows.length
    ? "已识别 " + rows.length + " 段台词。选择台词与角色后，可试听换声。"
    : "未识别到清晰对白。请核对台词语言，或尝试背景音较轻的片段。");
}

async function selectInput(file, demo) {
  if (state.pending || (!file && !demo)) return;
  if (!demo && !file.type.startsWith("video/") && !/\.(mp4|mov|mkv|webm|avi|m4v|mpeg|mpg)$/i.test(file.name)) {
    notice("请选择可播放的视频文件。");
    return;
  }
  resetJob();
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = file ? URL.createObjectURL(file) : null;
  state.file = file;
  state.demo = demo;
  displayInput(demo ? "media/original.mp4" : state.objectUrl, demo ? "窗边独白 · 内置试片" : file.name);
  notice();
  if (isLocal) await task(uploadLocal);
  else if (file && state.mode === "voice") await task(recognizeInBrowser);
  else {
    if (demo && state.mode === "voice") setRows(sampleLines);
    draw();
  }
}

async function switchMode(mode) {
  if (state.pending || mode === state.mode) return;
  state.mode = mode;
  resetJob();
  if (isLocal && state.sourceUrl) await task(uploadLocal);
  else if (state.file && mode === "voice") await task(recognizeInBrowser);
  else {
    if (state.demo && mode === "voice") setRows(sampleLines);
    notice();
    draw();
  }
}

function playFrom(video, time) {
  const start = () => {
    video.currentTime = time;
    video.play().catch(() => {});
  };
  if (video.readyState) start();
  else video.addEventListener("loadedmetadata",start,{once:true});
}

function compareResult(view, position = 0, play = false) {
  state.compare = view;
  pressed($("compare-input"), view === "input");
  pressed($("compare-output"), view === "output");
  resultVideo.src = view === "input" ? state.sourceUrl : state.result.path;
  if (play) playFrom(resultVideo, position);
  else resultVideo.addEventListener("loadedmetadata", () => {resultVideo.currentTime = position;},{once:true});
}

function showResult(path, download, text, filename = "") {
  clearOutput();
  state.result = {path};
  $("download").href = download;
  $("download").download = filename;
  $("result-note").textContent = text;
  sourceVideo.pause();
  compareResult("output");
  draw();
  $("output").scrollIntoView({block:"start",behavior:motion.matches ? "auto" : "smooth"});
}

async function browserProject() {
  if (!state.voiceProject) {
    const {createVoiceProject} = await import("./browser-voice.js" + new URL(import.meta.url).search);
    state.voiceProject = await createVoiceProject(state.file,notice);
  }
  return state.voiceProject;
}

async function renderLocal(body) {
  state.job = await waitForJob(await request("api/jobs/" + state.job.id + "/render",jsonBody(body)));
  if (!state.job.output || state.job.error) return null;
  return "api/jobs/" + state.job.id + "/output";
}

function demoVoicePath(row,role) {
  return "media/voice-" + row.id + "-" + roles[role][1] + ".mp4" + new URL(import.meta.url).search;
}

async function previewVoice() {
  const row = activeRow();
  const role = lineRole(row);
  if (!role) return;
  await task(async () => {
    clearPreview();
    sourceVideo.pause();
    resultVideo.pause();
    roleReference.pause();
    let path;
    let retained = false;
    let blended = false;
    if (isLocal) {
      const result = await renderLocal({edits:state.assignments,channel:true});
      if (!result) return;
      path = result + "?v=" + Date.now();
      retained = state.job.result?.edits?.some(edit =>
        Math.abs(edit.start - row.start) < .02 && edit.voice_strength === 0);
    } else if (state.demo) {
      path = demoVoicePath(row,role);
    } else {
      const preview = await (await browserProject()).preview(row,role);
      retained = preview.retained;
      blended = preview.blended;
      path = state.previewUrl = URL.createObjectURL(preview.blob);
    }
    previewRange = isLocal || state.demo ? row : null;
    voicePreview.src = path;
    $("voice-preview-label").textContent = retained ? "粤语复核未通过，此句保留原声。"
      : roles[role][0] + (blended ? " · 换声试听（混入部分原声）" : " · 换声试听");
    $("voice-listen").hidden = false;
    notice();
    playFrom(voicePreview,previewRange?.start ?? 0);
  },true);
}

async function run() {
  if (!isLocal) {
    if (!state.demo) {
      if (state.mode !== "voice" || !Object.keys(state.assignments).length) return;
      return task(async () => {
        voicePreview.pause();
        const {blob,retained,blended} = await (await browserProject()).export(state.rows,state.assignments);
        const path = URL.createObjectURL(blob);
        const filename = state.file.name.replace(/\.[^.]+$/,"") + "-换声.mp4";
        notice();
        const review = [];
        if (retained) review.push(retained + " 句粤语台词经复核后保留原声。");
        if (blended) review.push(blended + " 句粤语台词混入部分原声。");
        showResult(path,path,review.join("") || "已合成完整影片。",filename);
      },true);
    }
    const row = activeRow();
    const path = state.mode === "voice"
      ? demoVoicePath(row,lineRole(row))
      : "media/picture-" + $("film").value + ".mp4";
    const label = state.mode === "voice" ? roles[state.role][0] + " · 国语试片" : $("film").selectedOptions[0].textContent;
    showResult(path, path, label);
    return;
  }
  return task(async () => {
    const body = state.mode === "voice" ? {edits:state.assignments, channel:true}
      : {film:$("film").value, strength:Number($("strength").value)/100};
    const path = await renderLocal(body);
    if (!path) return;
    const retained = state.job.result?.edits?.filter(edit => edit.voice_strength === 0).length || 0;
    showResult(path + "?v=" + Date.now(), path + "?download=1", retained
      ? retained + " 句粤语台词经复核后保留原声。" : "");
  });
}

$("pick-file").onclick = $("change-file").onclick = () => $("file").click();
$("file").addEventListener("change", event => {
  selectInput(event.target.files[0], false);
  event.target.value = "";
});
const drop = document.querySelector(".upload-frame");
drop.addEventListener("dragover", event => {
  event.preventDefault();
  if (!state.pending) drop.classList.add("drag-over");
});
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("drag-over");
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("drag-over");
  selectInput(event.dataTransfer.files[0], false);
});
$("use-demo").onclick = () => selectInput(null, true);
$("retry-asr").onclick = () => task(recognizeInBrowser);
$("voice-mode").onclick = () => switchMode("voice");
$("picture-mode").onclick = () => switchMode("look");
$("process").onclick = run;
$("preview-voice").onclick = previewVoice;
for (const button of document.querySelectorAll("[data-reference]")) {
  button.onclick = () => {
    const role = button.dataset.reference;
    $("role-reference-label").textContent = roles[role][0] + " · 原片台词" +
      (role === "mood" ? " · 粤语" : "");
    $("role-reference-listen").hidden = false;
    const path = "media/reference-" + role + ".m4a";
    if (roleReference.getAttribute("src") !== path) roleReference.src = path;
    else roleReference.currentTime = 0;
    roleReference.play().catch(() => {});
  };
}
for (const card of cards) card.addEventListener("click", () => {
  const row = activeRow();
  if (!row || lineRole(row) === card.dataset.role) return;
  state.role = card.dataset.role;
  if (usesAssignments()) state.assignments[row.id] = state.role;
  clearPreview();
  clearOutput();
  draw();
});
$("retain-line").onclick = () => {
  delete state.assignments[state.active];
  clearPreview();
  clearOutput();
  draw();
};
$("play-line").onclick = () => {
  const row = activeRow();
  if (!row) return;
  voicePreview.pause();
  stopTime = row.end;
  playFrom(sourceVideo, row.start);
};
sourceVideo.addEventListener("timeupdate", () => {
  if (stopTime !== null && sourceVideo.currentTime >= stopTime) {
    sourceVideo.pause();
    stopTime = null;
  }
});
voicePreview.addEventListener("timeupdate", () => {
  if (previewRange && voicePreview.currentTime >= previewRange.end) voicePreview.pause();
});
voicePreview.addEventListener("play", () => {
  sourceVideo.pause();
  resultVideo.pause();
  roleReference.pause();
  if (previewRange && (voicePreview.currentTime < previewRange.start || voicePreview.currentTime >= previewRange.end)) {
    voicePreview.currentTime = previewRange.start;
  }
});
roleReference.addEventListener("play", () => {
  sourceVideo.pause();
  resultVideo.pause();
  voicePreview.pause();
});
for (const video of [sourceVideo,resultVideo]) video.addEventListener("play", () => {
  roleReference.pause();
  voicePreview.pause();
});
sourceVideo.addEventListener("loadstart", () => { stopTime = null; });
sourceVideo.addEventListener("error", () => {
  if (state.sourceUrl) notice("浏览器无法播放该文件。请尝试 H.264 编码的 MP4。");
});
$("strength").addEventListener("input", () => {$("strength-value").textContent = $("strength").value + "%";});
for (const view of ["input","output"]) $("compare-" + view).onclick = () => {
  if (state.result && state.compare !== view) compareResult(view, resultVideo.currentTime, !resultVideo.paused);
};
for (const radio of document.querySelectorAll("[name=language]")) radio.addEventListener("change", async () => {
  state.language = radio.value;
  if (isLocal && state.job?.mode === "voice") await task(async () => {
    setRows([]);
    clearPreview();
    clearOutput();
    state.job = await waitForJob(await request("api/jobs/" + state.job.id + "/analyse",jsonBody({language:state.language})));
    setRows(state.job.rows);
  });
  else if (!isLocal && state.file && state.mode === "voice") await task(recognizeInBrowser);
  else draw();
});

const reelFilms = [["大红灯笼高高挂",1991],["花样年华",2000],["小城之春",1948],["一江春水向东流",1947]];
const slides = [...document.querySelectorAll(".reel-slide")];
const reelControls = [...document.querySelectorAll(".reel-stops button")];
let reelIndex = 0;
let paused = motion.matches;
let interval;
function showSlide(index) {
  reelIndex = index;
  slides.forEach((image,i) => {
    image.classList.toggle("active",i === index);
    image.setAttribute("aria-hidden",String(i !== index));
  });
  reelControls.forEach((button,i) => {
    button.classList.toggle("active",i === index);
    button.setAttribute("aria-pressed",String(i === index));
  });
  $("reel-film").textContent = "《" + reelFilms[index][0] + "》";
  $("reel-year").textContent = reelFilms[index][1];
}
function scheduleReel() {
  clearInterval(interval);
  $("pause-reel").textContent = paused ? "▶" : "Ⅱ";
  $("pause-reel").setAttribute("aria-label",paused ? "播放轮播" : "暂停轮播");
  if (!paused && !document.hidden) interval = setInterval(() => showSlide((reelIndex + 1) % slides.length),4500);
}
reelControls.forEach((button,i) => button.onclick = () => {showSlide(i); scheduleReel();});
$("pause-reel").onclick = () => {paused = !paused; scheduleReel();};
document.addEventListener("visibilitychange",scheduleReel);
scheduleReel();

const researchToggle = $("research-toggle");
function showResearch(open, scroll = false) {
  researchToggle.classList.add("revealed");
  researchToggle.setAttribute("aria-expanded",String(open));
  $("research").hidden = !open;
  if (open && scroll) {
    $("research").focus({preventScroll:true});
    $("research").scrollIntoView({block:"start",behavior:motion.matches ? "auto" : "smooth"});
  }
}
researchToggle.onclick = () => showResearch($("research").hidden,true);
function revealResearchButton() {
  if (window.scrollY > 95) {
    researchToggle.classList.add("revealed");
    window.removeEventListener("scroll",revealResearchButton);
  }
}
window.addEventListener("scroll",revealResearchButton,{passive:true});
revealResearchButton();
if (window.location.hash === "#research") showResearch(true,true);

if (isLocal) {
  $("site-edition").textContent = "本地工作台";
  $("upload-note").textContent = "上传后在本机处理 · 最长 10 分钟";
  request("api/library").then(library => {
    state.library = library.roles;
    for (const option of $("film").options) {
      option.disabled = !library.roles.find(role => role.id === option.value)?.look_ready;
    }
    if ($("film").selectedOptions[0].disabled) {
      const available = [...$("film").options].find(option => !option.disabled);
      if (available) $("film").value = available.value;
    }
    $("use-demo").hidden = !library.demo_ready;
    draw();
  }).catch(error => notice(error.message));
}
draw();
