const byId = id => document.getElementById(id);
const player = byId("player");
const engine = byId("engine");
const startEnd = {1: [5.971, 7.196], 2: [8.873, 10.588]};
const roleNames = {yuwen: "玉纹", sufen: "素芬", songlian: "颂莲", sulizhen: "苏丽珍"};
const engines = {teacher: "OpenVoice V2", sample: "抽样蒸馏学生", full: "全片目录蒸馏学生"};
let mode = "voice";
let view = "processed";
let pauseAt = null;
let pendingMetadata = null;

const line = () => document.querySelector('input[name="line"]:checked').value;

function selectButton(button, active) {
  button.classList.toggle("selected", active);
  button.setAttribute("aria-pressed", String(active));
}

function changeMedia(path, position, shouldPlay) {
  if (pendingMetadata) player.removeEventListener("loadedmetadata", pendingMetadata);
  const ready = () => {
    pendingMetadata = null;
    player.currentTime = Math.max(0, Math.min(position, player.duration || 0));
    if (shouldPlay) player.play().catch(() => {});
  };
  const changed = player.getAttribute("src") !== path;
  if (!changed && player.readyState >= 1) {
    ready();
    return;
  }
  pendingMetadata = ready;
  player.addEventListener("loadedmetadata", ready, {once:true});
  if (changed) player.src = path;
}

function refresh(keepTime = false) {
  const role = byId("role").value;
  const canCompareModels = role === "yuwen" && line() === "2";
  if (!canCompareModels) engine.value = "teacher";
  engine.disabled = !canCompareModels;
  const model = engine.value;
  const film = byId("film");
  const suffix = model === "teacher" ? "" : "-" + model;
  const target = mode === "voice" ? `voice-${line()}-${role}${suffix}` : `picture-${film.value}`;
  const result = `media/${target}.mp4`;
  const label = mode === "voice" ? `${roleNames[role]} · ${engines[model]}` : film.selectedOptions[0].textContent;
  byId("download").href = result;
  byId("result-name").textContent = view === "original" ? "原始窗边独白" : label;
  byId("play-error").hidden = true;
  selectButton(byId("original"), view === "original");
  selectButton(byId("processed"), view === "processed");
  const previous = keepTime ? player.currentTime : 0;
  const wasPlaying = keepTime && !player.paused;
  if (!keepTime) {
    pauseAt = null;
    player.pause();
  }
  changeMedia(view === "original" ? "media/original.mp4" : result, previous, wasPlaying);
}

function switchMode(next) {
  mode = next;
  view = "processed";
  const voice = next === "voice";
  selectButton(byId("voice-mode"), voice);
  selectButton(byId("picture-mode"), !voice);
  byId("voice-options").hidden = !voice;
  byId("picture-options").hidden = voice;
  refresh();
}

function playAt(start, end) {
  pauseAt = end;
  changeMedia(player.getAttribute("src"), start, true);
}

byId("voice-mode").addEventListener("click", () => switchMode("voice"));
byId("picture-mode").addEventListener("click", () => switchMode("picture"));
for (const key of ["original", "processed"]) {
  byId(key).addEventListener("click", () => {
    if (view === key) return;
    view = key;
    refresh(true);
  });
}
for (const input of document.querySelectorAll("select, input[name='line']")) {
  input.addEventListener("change", () => {
    view = "processed";
    refresh();
  });
}
byId("play-line").addEventListener("click", () => playAt(...startEnd[line()]));
byId("play-picture").addEventListener("click", () => playAt(0, null));
player.addEventListener("timeupdate", () => {
  if (pauseAt !== null && player.currentTime >= pauseAt) {
    player.pause();
    pauseAt = null;
  }
});
player.addEventListener("error", () => {
  byId("play-error").textContent = "试片加载失败。可用下载链接打开视频。";
  byId("play-error").hidden = false;
});
refresh();
