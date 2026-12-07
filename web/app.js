const $ = (id) => document.getElementById(id);

const audioEl = $("audio-el");
const view = $("lyrics-view");
const form = $("form");
const runBtn = $("run");
const statusEl = $("status");
const drop = $("drop");
const fileInput = $("audio");
const fileLabel = $("file-label");
const fileNote = $("file-note");
const lyrics = $("lyrics");
const playBtn = $("play");
const iconPlay = $("icon-play");
const iconPause = $("icon-pause");
const seek = $("seek");
const curEl = $("cur");
const durEl = $("dur");

const state = {
  chars: [],
  lineEls: [],
  pointer: 0,
  activeLine: -1,
  activeEl: null,
  lastTime: 0,
  raf: 0,
};

let selectedFile = null;

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", Boolean(isError));
}

function setBusy(busy) {
  runBtn.disabled = busy;
  runBtn.textContent = busy ? "Считаю…" : "Выровнять";
}

function setFile(file) {
  selectedFile = file;
  fileLabel.textContent = file.name;
  fileNote.textContent = `${(file.size / 1048576).toFixed(1)} МБ`;
  drop.classList.add("has-file");
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) setFile(file);
});

["dragenter", "dragover"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("over");
  });
});

["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("over");
  });
});

drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) setFile(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile) {
    setStatus("Выберите аудиофайл.", true);
    return;
  }
  const text = lyrics.value.trim();
  if (!text) {
    setStatus("Вставьте текст песни.", true);
    return;
  }

  setBusy(true);
  setStatus("Загружаю и выравниваю. Для длинной песни это может занять до минуты.");
  try {
    const body = new FormData();
    body.append("audio", selectedFile, selectedFile.name);
    body.append("text", text);
    const response = await fetch("/api/align", { method: "POST", body });
    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error(`сервер вернул ${response.status}`);
    }
    if (!response.ok) {
      throw new Error(data.detail || `HTTP ${response.status}`);
    }
    renderResult(data);
    const low = data.confidence < 0.5;
    setStatus(
      `Готово. Уверенность модели: ${data.confidence.toFixed(2)}` +
        (low ? " — низкая, проверьте текст и качество вокала." : "")
    );
  } catch (error) {
    setStatus(`Не получилось: ${error.message}`, true);
  } finally {
    setBusy(false);
  }
});

function renderResult(data) {
  cancelAnimationFrame(state.raf);
  audioEl.pause();
  audioEl.src = data.audio_url;
  audioEl.load();
  iconPlay.hidden = false;
  iconPause.hidden = true;
  playBtn.setAttribute("aria-label", "Играть");
  playBtn.disabled = false;
  seek.disabled = false;

  state.chars = [];
  state.lineEls = [];
  state.pointer = 0;
  state.activeLine = -1;
  state.activeEl = null;
  state.lastTime = 0;
  view.innerHTML = "";

  const frag = document.createDocumentFragment();
  data.lines.forEach((line, lineIndex) => {
    const el = document.createElement("p");
    el.className =
      "lyr-line side-" + (line.side || "center") + (line.bg ? " bg" : "");
    const lineChars = [];
    for (let i = 0; i < line.text.length; i += 1) {
      const span = document.createElement("span");
      span.className = "ch";
      span.textContent = line.text[i];
      el.appendChild(span);
      const t = line.times && line.times[i] ? line.times[i] : null;
      lineChars.push({
        el: span,
        start: t ? t[0] : null,
        end: t ? t[1] : null,
        line: lineIndex,
      });
    }
    state.lineEls.push(el);
    state.chars.push(...lineChars);
    frag.appendChild(el);
  });
  view.appendChild(frag);

  let lastEnd = 0;
  for (const c of state.chars) {
    if (c.start === null || c.end === null) {
      c.start = lastEnd;
      c.end = lastEnd;
    } else {
      lastEnd = c.end;
    }
  }

  updateAt(0, true);
  if (state.chars.length) setFocusLine(state.chars[0].line);
  updateSeek();
}

function setFocusLine(lineIndex) {
  if (lineIndex === state.activeLine) return;
  state.activeLine = lineIndex;
  state.lineEls.forEach((el, i) => {
    el.classList.toggle("focus", i === lineIndex);
    el.classList.toggle("past", i < lineIndex);
  });
  const el = state.lineEls[lineIndex];
  if (el) el.scrollIntoView({ block: "center", behavior: "smooth" });
}

function updateAt(time, force) {
  const chars = state.chars;
  if (!chars.length) return;

  const jumped =
    force ||
    time < state.lastTime - 0.25 ||
    time - state.lastTime > 0.75;
  if (jumped) {
    for (const c of chars) c.el.classList.remove("sung", "active");
    if (state.activeEl) state.activeEl.classList.remove("active");
    state.activeEl = null;
    state.pointer = 0;
  }

  let p = state.pointer;
  while (p < chars.length && chars[p].end <= time) {
    chars[p].el.classList.add("sung");
    p += 1;
  }
  state.pointer = p;

  let activeEl = null;
  let activeIndex = -1;
  if (p < chars.length && chars[p].start <= time && time < chars[p].end) {
    activeEl = chars[p].el;
    activeIndex = p;
  }
  if (state.activeEl !== activeEl) {
    if (state.activeEl) state.activeEl.classList.remove("active");
    if (activeEl) activeEl.classList.add("active");
    state.activeEl = activeEl;
  }

  let focus;
  if (activeIndex >= 0) focus = chars[activeIndex].line;
  else if (p > 0) focus = chars[p - 1].line;
  else if (p < chars.length) focus = chars[p].line;
  else focus = chars[chars.length - 1].line;
  setFocusLine(focus);
  state.lastTime = time;
}

function updateSeek() {
  const duration = audioEl.duration;
  if (!isFinite(duration) || duration <= 0) return;
  seek.value = String(Math.round((audioEl.currentTime / duration) * 1000));
  curEl.textContent = fmtTime(audioEl.currentTime);
  durEl.textContent = fmtTime(duration);
}

function loop() {
  if (audioEl.paused) return;
  updateAt(audioEl.currentTime, false);
  updateSeek();
  state.raf = requestAnimationFrame(loop);
}

playBtn.addEventListener("click", () => {
  if (audioEl.paused) {
    audioEl.play().catch((error) => setStatus(error.message, true));
  } else {
    audioEl.pause();
  }
});

audioEl.addEventListener("play", () => {
  iconPlay.hidden = true;
  iconPause.hidden = false;
  playBtn.setAttribute("aria-label", "Пауза");
  cancelAnimationFrame(state.raf);
  loop();
});

audioEl.addEventListener("pause", () => {
  iconPlay.hidden = false;
  iconPause.hidden = true;
  playBtn.setAttribute("aria-label", "Играть");
  cancelAnimationFrame(state.raf);
  updateAt(audioEl.currentTime, true);
  updateSeek();
});

audioEl.addEventListener("loadedmetadata", updateSeek);
audioEl.addEventListener("timeupdate", () => {
  if (audioEl.paused) updateSeek();
});

seek.addEventListener("input", () => {
  const duration = audioEl.duration;
  if (!isFinite(duration) || duration <= 0) return;
  audioEl.currentTime = (Number(seek.value) / 1000) * duration;
  updateAt(audioEl.currentTime, true);
  updateSeek();
});
