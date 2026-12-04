const el = id => document.getElementById(id);
const state = {mode:"voice", library:[], source:null, demo:false, job:null, generation:0,
  selection:{}, cluster:null, look:null, role:null, previewURL:null, pending:false};
const busy = job => job && ["working","rendering"].includes(job.status);

function node(tag, text="", className="") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}
function error(message) {
  el("error").textContent = message || "";
  el("error").hidden = !message;
}
async function api(path, options={}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw Error(body.error || "无法处理请求。");
  return body;
}
function formatTime(seconds) {
  const mins = Math.floor(seconds/60);
  return String(mins).padStart(2,"0") + ":" +
    (seconds - mins * 60).toFixed(1).padStart(4,"0");
}
function setSource(file) {
  if (state.pending || busy(state.job)) return;
  state.generation++;
  state.job = null;
  state.selection = {};
  state.cluster = null;
  state.source = file;
  state.demo = false;
  error("");
  if (state.previewURL) URL.revokeObjectURL(state.previewURL);
  if (file) {
    state.previewURL = URL.createObjectURL(file);
    showVideo(state.previewURL, file.name);
  } else {
    state.previewURL = null;
    el("video").removeAttribute("src");
    el("video").load();
    el("preview").hidden = true;
    el("drop").hidden = false;
  }
  drawLines();
  draw();
}
function showVideo(url, name) {
  if (el("video").getAttribute("src") !== url) {
    if (state.onTick) el("video").removeEventListener("timeupdate", state.onTick);
    state.onTick = null;
    el("video").src = url;
  }
  el("filename").textContent = name;
  el("preview").hidden = false;
  el("drop").hidden = true;
}
function draw() {
  const j = state.job;
  el("voice-panel").hidden = state.mode !== "voice";
  el("look-panel").hidden = state.mode !== "look";
  el("language-label").hidden = state.mode !== "voice";
  el("analyse").hidden = state.mode !== "voice";
  const running = state.pending || !!busy(j);
  el("analyse").disabled = !(state.source || state.demo) || running;
  el("analyse").textContent = j ? "重新识别" : "识别台词";
  el("demo").disabled = running;
  el("change").disabled = running;
  el("choose").disabled = running;
  for (const button of document.querySelectorAll(".mode")) button.disabled = running;
  el("task-status").hidden = !running;
  if (busy(j)) {
    el("phase").textContent = j.phase;
    el("percent").textContent = Math.round(j.progress*100) + "%";
    el("progress").value = j.progress*100;
  } else if (state.pending) {
    el("phase").textContent = "正在读取片段";
    el("percent").textContent = "";
    el("progress").removeAttribute("value");
  }
  el("render-voice").disabled = !j || running || !Object.values(state.selection).some(Boolean);
  el("render-look").disabled = !(state.source || state.demo) || !state.look || running;
  el("selected-film").textContent = state.library.find(r => r.id === state.look)?.film || "";
  el("result").hidden = !j?.output;
  if (j?.output) {
    const url = "/api/jobs/" + j.id + "/output?v=" + state.generation;
    if (el("output").getAttribute("src") !== url) el("output").src = url;
    el("download").href = url + "&download=1";
    const edits = j.result?.edits || [];
    const retained = edits.filter(e => e.voice_strength === 0).length;
    const softened = edits.some(e => e.voice_strength > 0 && (e.voice_strength < 1 || e.converted_share < 1));
    el("review").hidden = !retained && !softened;
    el("review").textContent = retained
      ? retained + " 段粤语台词未通过转写复核，已保留原声。"
      : "已降低部分粤语台词的音色转换强度，以保留发音。";
  }
}
function drawLibrary() {
  const voice = state.mode === "voice";
  const ready = state.library.filter(r => voice ? r.voice_ready : r.look_ready);
  el("reference-title").textContent = voice ? "角色参考" : "母片参考";
  el("reference-count").textContent = ready.length + (voice ? " 个可用角色" : " 部可用影片");
  el("reference-audio").hidden = true;
  const box = el("references");
  box.replaceChildren();
  for (const item of state.library) {
    if (voice && item.language === "silent") continue;
    const available = voice ? item.voice_ready : item.look_ready;
    const active = item.id === (voice ? state.role : state.look);
    const card = node("button","","ref" + (active ? " selected" : "") + (available ? "" : " unavailable"));
    card.type = "button";
    card.setAttribute("aria-pressed", String(active));
    card.setAttribute("aria-disabled", String(!available));
    if (item.still) {
      const image = node("img");
      image.src = item.still;
      image.alt = "";
      card.append(image);
    } else card.append(node("span","","swatch"));
    const copy = node("span","","ref-text");
    copy.append(node("span",voice ? item.label : item.film,"role-name"));
    const subtitle = voice ? item.film : item.year + " · " + (item.profile === "mono" ? "黑白" : "彩色");
    copy.append(node("span",subtitle,"film-name"));
    const tag = available ? (voice ? (item.language === "yue" ? "粤语" : "试听") : "") : "待片源";
    card.append(copy,node("span",tag,"ref-tag"));
    card.addEventListener("click",() => {
      if (!available) return;
      if (voice) {
        state.role = item.id;
        drawLibrary();
        el("reference-note").textContent = item.reference_status + " · " + item.reference_count + " 个参考区间";
        const audio = el("reference-audio");
        audio.src = "/api/reference/" + item.id;
        audio.hidden = false;
        audio.play().catch(() => {});
      } else {
        state.look = item.id;
        drawLibrary();
        el("look-note").textContent = item.profile === "mono"
          ? "输出采用黑白灰阶，保留当前画面的构图和动作。"
          : "参考母片的色彩与颗粒。黑白输入保留黑白。";
        draw();
      }
    });
    box.append(card);
  }
  el("reference-note").textContent = voice
    ? "点选角色试听原片参考。替换对象在下方台词表中设置。"
    : "选择一部母片后，设置画面匹配强度。";
}
function drawLines() {
  const rows = state.job?.rows || [];
  const lines = el("lines"), tabs = el("speaker-tabs");
  lines.replaceChildren();
  tabs.replaceChildren();
  tabs.hidden = !rows.length;
  const groups = [...new Set(rows.map(r => r.cluster))];
  el("count").textContent = rows.length ? rows.length + " 条台词 · " + groups.length + " 组说话人" : "等待识别";
  if (!rows.length) {
    const done = state.job?.status === "ready";
    lines.append(node("p",done ? "没有识别出可替换的对白。" :
      "识别后的台词按时间排列。为需要替换的句子选择目标角色。","empty"));
    return;
  }
  for (const group of [null,...groups]) {
    const tab = node("button",group === null ? "全部" : "说话人 " + group,group === state.cluster ? "active" : "");
    tab.type = "button";
    tab.addEventListener("click",() => {state.cluster=group;drawLines();});
    tabs.append(tab);
  }
  const region = state.cluster === null ? rows : rows.filter(r => r.cluster === state.cluster);
  for (const row of region) {
    const container = node("div","","line");
    const seek = node("button",formatTime(row.start)+"–"+formatTime(row.end),"seek");
    seek.type = "button";
    seek.title = "试听这句台词";
    seek.addEventListener("click",() => {
      const video = el("video");
      video.currentTime = row.start;
      video.play().catch(() => {});
      const onTick = () => {
        if (video.currentTime >= row.end) {
          video.pause();
          video.removeEventListener("timeupdate",onTick);
        }
      };
      if (state.onTick) video.removeEventListener("timeupdate",state.onTick);
      state.onTick=onTick;
      video.addEventListener("timeupdate",onTick);
    });
    const dialogue = node("div","","line-text");
    dialogue.append(node("span",row.text || "［识别不明确］"), node("br"));
    let desc = "说话人 " + row.cluster;
    if (row.language === "yue") desc += " · 粤语";
    if (row.overlap > .2) desc += " · 多人重叠";
    dialogue.append(node("small",desc));
    const select = node("select");
    select.setAttribute("aria-label","台词 "+row.id+" 的目标角色");
    select.append(new Option(row.overlap > .2 ? "多人重叠，保留原声" : "保留原声",""));
    state.library.filter(r=>r.voice_ready).forEach(r=>select.append(new Option(r.label+" · "+r.film,r.id)));
    select.value=state.selection[row.id] || "";
    select.disabled = row.overlap > .2 || state.pending || !!busy(state.job);
    select.addEventListener("change",() => {
      if (select.value) state.selection[row.id] = select.value;
      else delete state.selection[row.id];
      draw();
    });
    container.append(seek,dialogue,select);
    lines.append(container);
  }
}
async function monitor(expected) {
  while (busy(state.job) && expected === state.generation) {
    const id = state.job.id;
    await new Promise(resolve => setTimeout(resolve,750));
    if (expected !== state.generation) return;
    const value = await api("/api/jobs/"+id);
    if (expected !== state.generation) return;
    state.job = value;
    draw();
  }
  if (expected !== state.generation) return;
  error(state.job?.error || "");
  drawLines();
}
async function perform(task) {
  error("");
  try {await task();} catch (err) {error(err.message);draw();}
}
async function upload() {
  if (!state.source && !state.demo) throw Error("请先选择视频。");
  const data = new FormData();
  data.append("mode",state.mode);
  data.append("language",el("language").value);
  if (state.demo) data.append("demo","1");
  else data.append("file",state.source);
  const id=++state.generation;
  state.pending = true;
  draw();
  let value;
  try {value=await api("/api/jobs",{method:"POST",body:data});}
  finally {state.pending=false;draw();}
  if (id!==state.generation) return false;
  state.job=value;
  showVideo("/api/jobs/"+value.id+"/input",value.name);
  draw();
  await monitor(id);
  return id===state.generation;
}
async function chooseMode(mode) {
  if (mode === state.mode || state.pending || busy(state.job)) return;
  state.generation++;
  state.mode = mode;
  state.job = null;
  state.selection = {};
  state.cluster = null;
  for (const button of document.querySelectorAll(".mode")) {
    button.classList.toggle("active",button.dataset.mode===mode);
    button.setAttribute("aria-pressed",String(button.dataset.mode===mode));
  }
  drawLibrary();
  drawLines();
  draw();
  error("");
  if (mode === "voice" && (state.source || state.demo)) await perform(upload);
}
function selectUpload(file) {
  if (!file || state.pending || busy(state.job)) return;
  setSource(file);
  perform(upload);
}
async function startJobAction(action, body) {
  if (!state.job || state.pending || busy(state.job)) return false;
  const generation = ++state.generation;
  state.pending = true;
  draw();
  drawLines();
  try {
    state.job = await api("/api/jobs/"+state.job.id+"/"+action, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    });
  } finally {
    state.pending = false;
    draw();
    drawLines();
  }
  await monitor(generation);
  return generation === state.generation;
}
async function render(mode) {
  if (state.pending || busy(state.job)) return;
  if (!state.job && !(await upload())) return;
  const engine = el("engine").value;
  const body=mode==="voice" ? {edits:state.selection,student:engine==="full" ? "full" : engine==="student",channel:el("channel").checked}
    : {film:state.look,strength:Number(el("strength").value)/100};
  if (await startJobAction("render",body) && state.job?.output)
    el("result").scrollIntoView({behavior:"smooth",block:"start"});
}

document.querySelectorAll(".mode").forEach(button=>button.addEventListener("click",()=>chooseMode(button.dataset.mode)));
el("choose").addEventListener("click",()=>el("file").click());
el("change").addEventListener("click",()=>el("file").click());
el("file").addEventListener("change",e=>{selectUpload(e.target.files[0]); e.target.value="";});
el("drop").addEventListener("dragover",e=>{e.preventDefault();el("drop").classList.add("drag");});
el("drop").addEventListener("dragleave",()=>el("drop").classList.remove("drag"));
el("drop").addEventListener("drop",e=>{e.preventDefault();el("drop").classList.remove("drag");selectUpload(e.dataTransfer.files[0]);});
el("demo").addEventListener("click",()=>perform(async()=>{
  setSource(null);
  state.demo=true;
  await upload();
}));
el("analyse").addEventListener("click",()=>perform(async()=>{
  if (state.pending || busy(state.job)) return;
  if(!state.job){ await upload();return; }
  state.selection={};state.cluster=null;
  await startJobAction("analyse",{language:el("language").value});
}));
el("strength").addEventListener("input",()=>{el("strength-value").value=el("strength").value+"%";});
el("render-voice").addEventListener("click",()=>perform(()=>render("voice")));
el("render-look").addEventListener("click",()=>perform(()=>render("look")));
perform(async()=>{
  const l=await api("/api/library");
  state.library=l.roles;
  state.look=l.roles.find(r=>r.id==="spring"&&r.look_ready)?.id || l.roles.find(r=>r.look_ready)?.id || null;
  el("engine").querySelector('[value="student"]').disabled=!l.student_ready;
  const full = el("engine").querySelector('[value="full"]');
  full.hidden = full.disabled = !l.full_student_ready;
  el("demo").hidden=!l.demo_ready;
  drawLibrary();
  draw();
});
