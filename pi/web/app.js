(() => {
"use strict";
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const COLORS = { red: "#ff4d5e", green: "#3ddc97", blue: "#4d7cff", yellow: "#ffd447",
                 cyan: "#38e1ff", magenta: "#d65cff", white: "#ffffff" };

let ws = null, cfg = {}, params = [], snap = null, lastEvent = null, myId = null;
let view = "overlay";
try { view = localStorage.getItem("view") || view; } catch (e) {}
const VIEW_ORDER = ["raw", "overlay", "mask", "pipeline"];
const inputs = {};   // tuning key -> {el, out, p}
window.onStateHooks = window.onStateHooks || [];   // extra scripts push (state) => {...} here

/* ------------------------------------------------------------ hooks for the other scripts (calib.js, autopilot.js, sessions.js)
   G7.on("state" | "hello" | "cfg", fn) is called after app.js has handled each message; the same data is also
   dispatched as window events "car:state", "car:hello", "car:cfg" (event.detail). */
const hooks = { state: [], hello: [], cfg: [] };
function emit(kind, data) {
  for (const fn of hooks[kind]) { try { fn(data); } catch (e) { console.error(`[${kind} hook]`, e); } }
  try { window.dispatchEvent(new CustomEvent("car:" + kind, { detail: data })); } catch (e) { console.error(e); }
  try { document.dispatchEvent(new CustomEvent("g7:" + kind, { detail: data })); } catch (e) { console.error(e); }
}

/* ------------------------------------------------------------ websocket */
const send = (o) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); };
let lastMsg = 0, retry = null;

function connect() {
  clearTimeout(retry);
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws`);
  ws = sock;
  sock.onopen = () => { lastEvent = null; lastMsg = performance.now(); setPill("pLink", "ok", "Connected"); };
  sock.onclose = () => {
    if (ws !== sock) return;              // an old socket the watchdog already replaced
    setPill("pLink", "bad", "Offline - reconnecting");
    $("feedEmpty").textContent = "Connection lost - retrying...";
    $("feedEmpty").style.display = "";
    document.body.classList.add("offline");
    retry = setTimeout(connect, 1000);
  };
  sock.onmessage = (e) => {
    if (ws !== sock) return;
    lastMsg = performance.now();
    let m;
    try { m = JSON.parse(e.data); } catch (err) { return; }
    if (m.t === "hello") onHello(m);
    else if (m.t === "state") onState(m);
    else if (m.t === "cfg") { cfg = m.cfg; syncCfg(); }
  };
}
// A Wi-Fi drop can leave the socket "open" for a long time without data: after 2.5 s of silence, start again.
setInterval(() => {
  if (ws && ws.readyState === 1 && performance.now() - lastMsg > 2500) {
    const old = ws;
    ws = null;
    try { old.close(); } catch (e) {}
    setPill("pLink", "bad", "No data - reconnecting");
    document.body.classList.add("offline");
    connect();
  }
}, 1000);

function setPill(id, cls, text) {
  const el = $(id);
  el.className = "pill " + (cls || "");
  const em = el.querySelector("em");
  if (em) em.textContent = text;
}

/* ------------------------------------------------------------ video feed */
function setView(v) {
  view = v;
  try { localStorage.setItem("view", v); } catch (e) {}
  document.querySelectorAll("#viewTabs button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  $("stage").classList.toggle("wide", v === "pipeline");
  startFeed();
}
function startFeed() {
  $("feed").src = `/stream/${view}?_=${Date.now()}`;
}
$("feed").onload = () => { $("feedEmpty").style.display = "none"; };
$("feed").onerror = () => {
  $("feedEmpty").textContent = "No video - retrying...";
  $("feedEmpty").style.display = "";
  setTimeout(startFeed, 1500);
};
document.querySelectorAll("#viewTabs button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("btnFull").onclick = toggleFullscreen;
$("btnLearn").onclick = () => send({ t: "calibrate_tape" });
let recOn = false;
$("btnRec").onclick = () => send({ t: "record", on: !recOn });
function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("stage").requestFullscreen().catch(() => {});
}

/* ------------------------------------------------------------ hello / config */
function onHello(m) {
  myId = m.id; params = m.params; cfg = m.cfg;
  document.body.classList.remove("offline");
  buildTuning();
  buildSwatches(m.colors);
  buildLedModes(m.led_modes);
  buildSongs(m.songs);
  syncCfg();
  setView(view);
  emit("hello", m);
}

function bindSpeedSlider(el, out) {
  el.addEventListener("input", () => {
    out.textContent = el.value + "%";
    setParam(el.dataset.key, +el.value);
  });
}
bindSpeedSlider($("sManual"), $("oManual"));
bindSpeedSlider($("sAuto"), $("oAuto"));

const timers = {};
function setParam(key, value) {
  cfg[key] = value;
  clearTimeout(timers[key]);
  timers[key] = setTimeout(() => send({ t: "set", key, value }), 60);
}

/* Tuning: groups fold (remembered), a search box, "changed only", and a reset button on every changed setting. */
const esc = (x) => String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let tuneOpen = {};
try { tuneOpen = JSON.parse(localStorage.getItem("tuneOpen") || "{}") || {}; } catch (e) {}
let tuneFiltering = false;
const ATLAS_GROUP = "Atlas";
// settings that mean nothing while the ATLAS model drives (greyed with a note when it is selected)
const ATLAS_IGNORES = new Set(["auto_speed", "drive_profile", "speed_override_mps", "guide_speed_mps", "auto_gaze", "vision_mode"]);
function buildTuning() {
  const root = $("tuning");
  root.innerHTML = "";
  for (const k of Object.keys(inputs)) delete inputs[k];
  const groups = {};
  if (ATLAS_GROUP) groups[ATLAS_GROUP] = [];          // the ATLAS settings come first
  for (const p of params) {
    if (p.key === "manual_speed" || p.key === "auto_speed") continue;
    (groups[p.group] = groups[p.group] || []).push(p);
  }
  for (const [name, list] of Object.entries(groups)) {
    if (!list.length) continue;
    const g = document.createElement("details");
    g.className = "tgroup";
    g.dataset.group = name;
    g.open = !!tuneOpen[name];
    g.innerHTML = `<summary><h3>${esc(name)}</h3><span class="tcount"></span></summary><div class="tbody"></div>`;
    g.addEventListener("toggle", () => {
      if (tuneFiltering) return;
      tuneOpen[name] = g.open;
      try { localStorage.setItem("tuneOpen", JSON.stringify(tuneOpen)); } catch (e) {}
    });
    const body = g.querySelector(".tbody");
    for (const p of list) {
      const row = document.createElement("div");
      row.className = "trow";
      row.dataset.key = p.key;
      row.dataset.search = `${p.label} ${p.key} ${p.hint || ""} ${name}`.toLowerCase();
      const hint = (p.hint ? `<p class="thint">${esc(p.hint)}</p>` : "")
        + (ATLAS_IGNORES.has(p.key) ? '<p class="thint atlas-note">Not used by ATLAS (classic models only).</p>' : "");
      if (ATLAS_IGNORES.has(p.key)) row.classList.add("na-atlas");
      const reset = p.default === undefined ? "" :
        `<button class="treset" type="button" title="Back to the default: ${esc(fmtAny(p, p.default))}" aria-label="Reset ${esc(p.label)}">&#8634;</button>`;
      if (p.kind === "bool") {
        row.innerHTML = `<label class="toggle"><span>${esc(p.label)}</span><input type="checkbox"></label>${reset}${hint}`;
        const el = row.querySelector("input");
        el.onchange = () => { setParam(p.key, el.checked); markChanged(); };
        inputs[p.key] = { el, p, row };
      } else if (p.kind === "choice") {
        row.innerHTML = `<label class="toggle"><span>${esc(p.label)}</span><select>${p.choices.map((c) => `<option>${esc(c)}</option>`).join("")}</select></label>${reset}${hint}`;
        const el = row.querySelector("select");
        el.onchange = () => { setParam(p.key, el.value); markChanged(); };
        inputs[p.key] = { el, p, row };
      } else {
        row.innerHTML = `<label class="slider"><span>${esc(p.label)}</span><output></output><input type="range" min="${p.lo}" max="${p.hi}" step="${p.step}"></label>${reset}${hint}`;
        const el = row.querySelector("input"), out = row.querySelector("output");
        el.oninput = () => { out.textContent = fmt(p, +el.value); setParam(p.key, +el.value); markChanged(); };
        inputs[p.key] = { el, out, p, row };
      }
      const rb = row.querySelector(".treset");
      if (rb) rb.onclick = () => { setParam(p.key, p.default); syncCfg(); };
      body.appendChild(row);
    }
    root.appendChild(g);
  }
  applyTuneFilter();
}
function fmt(p, v) {
  const d = p.step >= 1 ? 0 : p.step >= 0.1 ? 1 : p.step >= 0.01 ? 2 : 4;
  return (+v).toFixed(d);
}
function fmtAny(p, v) { return p.kind === "bool" ? (v ? "on" : "off") : p.kind === "choice" ? String(v) : fmt(p, v); }
function isDefault(p, v) {
  if (p.default === undefined || v === undefined) return true;
  if (p.kind === "bool") return !!v === !!p.default;
  if (p.kind === "choice") return v === p.default;
  return Math.abs(+v - +p.default) < Math.max(+p.step || 0, 1e-9) / 2;
}
function markChanged() {
  let total = 0;
  const per = {};
  for (const it of Object.values(inputs)) {
    if (!it.row) continue;
    const v = cfg[it.p.key];
    const changed = !isDefault(it.p, v);
    it.row.classList.toggle("changed", changed);
    if (changed) { total++; per[it.p.group] = (per[it.p.group] || 0) + 1; }
  }
  document.querySelectorAll("#tuning .tgroup").forEach((g) => {
    const n = per[g.dataset.group] || 0;
    g.querySelector(".tcount").textContent = n ? `${n} changed` : "";
  });
  $("tuneInfo").textContent = total ? `${total} changed, saved automatically` : "all at defaults";
}
function applyTuneFilter() {
  const words = $("tuneSearch").value.toLowerCase().split(/\s+/).filter(Boolean);
  const changedOnly = $("tuneChanged").checked;
  tuneFiltering = true;
  document.querySelectorAll("#tuning .tgroup").forEach((g) => {
    let shown = 0;
    g.querySelectorAll(".trow").forEach((r) => {
      const ok = words.every((w) => r.dataset.search.includes(w)) && (!changedOnly || r.classList.contains("changed"));
      r.hidden = !ok;
      if (ok) shown++;
    });
    g.hidden = shown === 0;
    g.open = (words.length || changedOnly) ? shown > 0 : !!tuneOpen[g.dataset.group];
  });
  // the "toggle" events fire later (asynchronously): keep ignoring them until then
  setTimeout(() => { tuneFiltering = false; }, 0);
}
$("tuneSearch").addEventListener("input", applyTuneFilter);
$("tuneSearch").addEventListener("keydown", (e) => { if (e.key === "Escape") { $("tuneSearch").value = ""; applyTuneFilter(); $("tuneSearch").blur(); } });
$("tuneChanged").addEventListener("change", () => { markChanged(); applyTuneFilter(); });
$("tuneFold").onclick = () => {
  const groups = [...document.querySelectorAll("#tuning .tgroup")].filter((g) => !g.hidden);
  const open = !groups.every((g) => g.open);
  for (const g of groups) { g.open = open; tuneOpen[g.dataset.group] = open; }
  try { localStorage.setItem("tuneOpen", JSON.stringify(tuneOpen)); } catch (e) {}
  $("tuneFold").textContent = open ? "Close all" : "Open all";
};
function syncCfg() {
  for (const [key, it] of Object.entries(inputs)) {
    if (document.activeElement === it.el || cfg[key] === undefined) continue;
    if (it.p.kind === "bool") it.el.checked = !!cfg[key];
    else if (it.p.kind === "choice") it.el.value = cfg[key];
    else { it.el.value = cfg[key]; it.out.textContent = fmt(it.p, cfg[key]); }
  }
  for (const [el, out] of [[$("sManual"), $("oManual")], [$("sAuto"), $("oAuto")]]) {
    const v = cfg[el.dataset.key];
    if (v !== undefined && document.activeElement !== el) { el.value = v; out.textContent = v + "%"; }
  }
  const lim = (k, a) => cfg[k] !== undefined ? cfg[k] : a;
  $("sPan").min = lim("cam_pan_min", 0); $("sPan").max = lim("cam_pan_max", 180);
  $("sTilt").min = lim("cam_tilt_min", 0); $("sTilt").max = lim("cam_tilt_max", 180);
  $("btnRings").setAttribute("aria-pressed", String(!!cfg.show_rings));
  markChanged();
  drawPad();
  emit("cfg", cfg);
}
$("btnCfgReset").onclick = () => { if (confirm("Reset every setting to its default?")) send({ t: "cfg_reset" }); };

/* ------------------------------------------------------------ state updates */
function onState(m) {
  snap = m;
  for (const f of window.onStateHooks) { try { f(m); } catch (e) { console.error(e); } }   // extra scripts
  const tr = m.track;
  if (m.driver === myId) setPill("pLink", "ok", "Connected");
  else setPill("pLink", "bad", "Viewing only - another console drives");
  // "opencv" on a Pi means the Pi camera could not start: its colours will be wrong, so say so.
  const camFailed = m.camera === "none" || (m.camera === "opencv" && !!m.camera_error);
  setPill("pCam", camFailed ? "bad" : "ok", m.camera === "none" ? "No camera" : camFailed ? "opencv (Pi camera failed)" : m.camera);
  $("pCam").title = m.camera_error || "";
  $("viewerBar").hidden = myId === null || m.driver === myId;
  updateStatus(m);

  $("banner").hidden = !m.estop;
  const tag = $("modeTag");
  tag.className = "mode" + (m.estop ? " stop" : m.mode === "auto" ? " auto" : "");
  tag.textContent = m.estop ? "STOPPED" : m.mode === "auto" ? "AUTOPILOT" : "MANUAL";
  $("btnAuto").setAttribute("aria-pressed", String(m.mode === "auto"));
  $("btnAuto").classList.toggle("ready", m.mode !== "auto" && !!m.line_ready);
  $("autoSub").textContent = m.mode !== "auto" ? (m.line_ready ? "Ready: line under the car" : "Put the car on the tape to start")
    : m.auto_state === "search" ? "Searching for the line..."
    : m.auto_state === "blocked" ? `Waiting: obstacle ${m.obstacle && m.obstacle.cm != null ? m.obstacle.cm + " cm" : ""} ahead`
    : m.plan && m.plan.limit && m.plan.limit !== "cruise" ? `Following · speed set by ${m.plan.limit}` : "Following the line";

  // Steering is by speed difference between the two front wheels: show their speeds.
  $("carIcon").style.transform = `rotate(${m.steer * 22}deg)`;
  const [wl, wr] = m.wheels;
  for (const [id, w] of [["wheelL", wl], ["wheelR", wr]]) {
    const a = Math.min(1, Math.abs(w) / 100);
    $(id).style.fill = w === 0 ? "#0a0f1a" : w > 0 ? `rgba(56,225,255,${0.25 + 0.75 * a})` : `rgba(255,179,71,${0.25 + 0.75 * a})`;
  }
  $("vL").textContent = wl; $("vR").textContent = wr;
  $("vTurn").textContent = Math.abs(m.steer) < 0.05 ? "straight" : m.steer > 0 ? "turning right" : "turning left";
  const fill = $("speedFill"), v = m.speed;
  fill.style.left = (v >= 0 ? 50 : 50 + v / 2) + "%";
  fill.style.width = Math.abs(v) / 2 + "%";
  fill.classList.toggle("nitro", m.nitro);
  fill.classList.toggle("rev", v < 0);
  $("vSpeed").textContent = Math.round(v);
  $("vState").textContent = m.estop ? "EMERGENCY STOP" : !m.link ? "No link"
    : m.nitro ? "NITRO" : m.mode === "auto" ? (m.auto_state === "search" ? "Searching" : "Autopilot")
    : Math.abs(v) > 1 ? "Driving" : "Idle";
  $("nitroGlow").classList.toggle("on", m.nitro);
  $("hDiff").hidden = !m.diff;
  updateKart(m.kart);

  const mark = $("errMark");
  mark.style.left = 50 + clamp(tr.err, -1, 1) * 50 + "%";
  mark.classList.toggle("lost", !tr.found);
  $("errFar").style.left = 50 + clamp(tr.far, -1, 1) * 50 + "%";
  $("errFar").style.visibility = tr.found ? "visible" : "hidden";
  const sgn = (x, d) => (x > 0 ? "+" : "") + x.toFixed(d);
  if (tr.metric) {   // bird's-eye detector: real units
    $("vErr").textContent = tr.found ? sgn(tr.offset_cm, 1) + " cm" : "no line";
    $("vTrack").textContent = tr.found
      ? `angle ${sgn(tr.heading, 0)}°  ·  curve ${sgn(tr.curv, 2)}/m  ·  sees ${tr.visible_cm} cm`
        + (tr.junction_cm !== null ? `  ·  junction ${tr.junction_cm} cm` : "")
      : tr.reason;
    $("hErr").textContent = `off ${sgn(tr.offset_cm, 1)} cm`;
    $("hHdg").textContent = `ang ${sgn(tr.heading, 0)}°`;
  } else {
    $("vErr").textContent = tr.found ? sgn(tr.err, 2) : "no line";
    $("vTrack").textContent = tr.found ? `heading ${sgn(tr.heading, 0)}°  ·  thr ${tr.thr}` : tr.reason;
    $("hErr").textContent = `err ${tr.err.toFixed(2)}`;
    $("hHdg").textContent = `hdg ${tr.heading.toFixed(0)}°`;
  }
  const hl = $("hLine");
  const good = tr.metric ? tr.usable : tr.found;           // metric: long enough and confident enough for the autopilot
  hl.className = "chip " + (good ? "ok" : tr.found ? "warn" : "bad");
  hl.textContent = good ? "● LINE LOCKED" : tr.found ? "◐ LINE WEAK" : "○ LINE LOST";
  hl.title = tr.found && !good ? "Something bright was found, but it is too short or too uncertain to follow" : "";
  $("hConf").textContent = `conf ${(tr.conf * 100).toFixed(0)}%`;
  $("hCalib").hidden = !m.calib_off;
  $("hCalib").textContent = m.calib_known ? "camera moved - click to recalibrate" : "camera not calibrated - click to calibrate";
  $("btnLearn").hidden = tr.metric && cfg.vision_mode !== "tape";   // tape: re-learn the tape colour
  recOn = !!m.rec;
  $("btnRec").setAttribute("aria-pressed", String(recOn));
  $("btnRec").innerHTML = recOn ? `&#9679; Rec ${m.rec.secs} s` : "&#9679; Rec";
  $("btnCalibCam").hidden = !tr.metric;
  drawPlan(m.plan, m.mode === "auto");

  pushChart(tr.found ? tr.err : null, m.steer, m.speed / 100);

  if (document.activeElement !== $("sPan") && !padDrag) {
    $("sPan").value = m.cam.pan; $("oPan").textContent = Math.round(m.cam.pan) + "°";
  }
  if (document.activeElement !== $("sTilt") && !padDrag) {
    $("sTilt").value = m.cam.tilt; $("oTilt").textContent = Math.round(m.cam.tilt) + "°";
  }
  drawPad();

  document.querySelectorAll(".songs button").forEach((b) => b.classList.toggle("on", b.dataset.name === m.playing));
  const np = $("nowPlaying");
  np.hidden = !m.playing;
  np.textContent = "♫ Now playing: " + m.playing;
  document.querySelectorAll("#swatches button").forEach((b) => b.classList.toggle("on", m.led.mode === "solid" && b.dataset.c === m.led.color));
  document.querySelectorAll("#ledModes button").forEach((b) => b.classList.toggle("on", b.dataset.m === m.led.mode));

  if (lastEvent === null) lastEvent = m.events.reduce((a, ev) => Math.max(a, ev.id), 0);  // skip history on connect
  for (const ev of m.events) {
    if (ev.id <= lastEvent) continue;
    lastEvent = ev.id;
    toast(ev.text, ev.level);
    if (ev.rumble) rumble();
  }
  emit("state", m);
}

/* Status strip in the header: what the car is doing, readable from across the room. Optional parts (model,
   safety, odometry, gaze, obstacle, session) appear only when the server sends them. */
const AUTO_TEXT = { follow: "following", memory: "following its memory", search: "searching", blocked: "waiting: obstacle",
                    checking: "checking an obstacle", end: "end of line", lost: "line lost", idle: "starting" };
function setSt(id, text, state) {
  const el = $(id), b = el.querySelector("b");
  if (b.textContent !== text) b.textContent = text;
  if (state !== undefined) el.dataset.state = state;
}
function modelLabel() {
  const model = cfg.auto_model !== undefined ? cfg.auto_model : "pursuit";
  const s = cfg.auto_safety !== undefined ? ` · safety ${cfg.auto_safety}` : "";
  if (model === "atlas") return `ATLAS${s}` + (cfg.atlas_max_speed !== undefined ? ` · top ${cfg.atlas_max_speed}%` : "");
  if (cfg.vision_mode === "simple") return "simple PID (no model)";     // the PID drives: model and gaze unused
  return model + s;
}
/* Vision health: few frames or a long delay make every autopilot react late (it was the hidden cause of bad runs). */
const FPS_LOW = 8, LAT_HIGH = 150;
let health = null;          // GET /api/health (simple.js polls it): CPU temperature, version
function visionHealth(m) {
  const v = m.vision || {};
  const fps = typeof v.fps === "number" ? v.fps : m.fps, lat = typeof v.lat_ms === "number" ? v.lat_ms : m.latency;
  return { fps, lat, proc: typeof v.proc_ms === "number" ? v.proc_ms : m.proc_ms,
           bad: (typeof fps === "number" && fps < FPS_LOW) || (typeof lat === "number" && lat > LAT_HIGH) };
}
function updateStatus(m) {
  const mode = m.estop ? "stop" : !m.link ? "nolink" : m.mode === "auto" ? "auto" : "manual";
  setSt("stMode", { stop: "Stopped", nolink: "No link", auto: "Autopilot", manual: "Manual" }[mode], mode);
  const auto = m.mode === "auto";
  setSt("stAuto", auto ? (AUTO_TEXT[m.auto_state] || m.auto_state) : m.line_ready ? "ready to start" : "off",
        auto ? (["search", "lost", "blocked"].includes(m.auto_state) ? "warn" : "ok") : m.line_ready ? "ready" : "");
  setSt("stModel", modelLabel(), cfg.auto_model !== "atlas" && cfg.vision_mode === "simple" ? "warn" : "");
  const vh = visionHealth(m);
  const temp = health && typeof health.cpu_temp_c === "number" ? health.cpu_temp_c : null, hot = temp !== null && temp >= 80;
  setSt("stVision", typeof vh.fps === "number" ? `${vh.fps.toFixed(0)} fps · ${Math.round(vh.lat)} ms` + (hot ? ` · ${temp.toFixed(0)}°C` : "")
    : "--", vh.bad || hot ? "warn" : "ok");
  $("stVision").title = (hot ? `The Pi is hot (${temp.toFixed(0)} °C): it slows itself down. ` : "") + (vh.bad ? `Too slow for the autopilot (needs ${FPS_LOW}+ fps and under ${LAT_HIGH} ms): it will react late. `
    + "Close other camera views / tabs, check the CPU temperature, lower the image size. " : "")
    + `Camera processing: ${typeof vh.fps === "number" ? vh.fps.toFixed(1) : "--"} frames/s, ${vh.lat} ms from the picture to the decision`
    + (typeof vh.proc === "number" ? ` (${vh.proc.toFixed(0)} ms of computing per frame)` : "") + "."
    + (temp !== null ? ` CPU ${temp.toFixed(0)} °C.` : "");
  const vodo = m.vodo && typeof m.vodo.speed_mps === "number" ? m.vodo.speed_mps : null;
  setSt("stSpeed", `${Math.round(m.speed)}%` + (vodo !== null ? `  ${vodo.toFixed(2)} m/s` : ""));
  const lim = auto && m.plan && m.plan.limit ? String(m.plan.limit) : "--";
  setSt("stLimit", lim, lim !== "--" && lim !== "cruise" && lim !== "top speed" ? "warn" : "");
  $("stLimit").title = "What limits the autopilot speed right now" + (lim !== "--" ? `: ${lim}` : "");
  const ses = m.session || null;
  let rec = "off", recState = "";
  if (ses && ses.active) { rec = `REC ${Math.floor(ses.active.secs)} s`; recState = "on"; }
  else if (m.rec) { rec = `camera ${m.rec.secs} s`; recState = "on"; }
  else if (ses && ses.on) rec = "on engage";
  setSt("stRec", rec, recState);
  // optional chips on the video
  const ob = m.obstacle;
  $("hObs").hidden = !(ob && ob.cm !== null && ob.cm !== undefined);
  if (!$("hObs").hidden) $("hObs").textContent = `obstacle ${ob.cm} cm${ob.blocked ? ", waiting" : ""}`;
  $("hVodo").hidden = vodo === null;
  if (vodo !== null) $("hVodo").textContent = `odo ${vodo.toFixed(2)} m/s${m.vodo.moving === false ? " (still)" : ""}`;
  const gz = m.gaze;
  $("hGaze").hidden = !gz || gz.active === false || gz.on === false;
  if (gz) $("hGaze").textContent = "gaze " + (typeof gz === "object" ? (gz.state || gz.mode || "on") : String(gz));
  $("hRec").hidden = !(ses && ses.active);
}

function toast(text, level) {
  const t = document.createElement("div");
  t.className = "toast " + (level || "");
  t.textContent = text;
  $("toasts").appendChild(t);
  setTimeout(() => t.remove(), 4200);
}

/* ------------------------------------------------------------ buttons */
const act = {
  estop: () => send({ t: "estop" }),
  reset: () => send({ t: "reset" }),
  auto: () => send({ t: "autopilot", on: !(snap && snap.mode === "auto") }),
  horn: () => send({ t: "sfx", name: "horn" }),
  stopMusic: () => send({ t: "music_stop" }),
  camCenter: () => send({ t: "cam_preset", name: "center" }),
  camLine: () => send({ t: "cam_preset", name: "line" }),
  speedStep: (d) => {
    const key = snap && snap.mode === "auto" ? "auto_speed" : "manual_speed";
    const v = clamp((cfg[key] || 50) + d, 10, 100);
    setParam(key, v); syncCfg();
  },
  nextView: (d) => setView(VIEW_ORDER[(VIEW_ORDER.indexOf(view) + d + 4) % 4]),
  nextLed: () => {
    const modes = [...document.querySelectorAll("#ledModes button")].map((b) => b.dataset.m);
    const cur = snap ? modes.indexOf(snap.led.mode) : -1;
    send({ t: "led", mode: modes[(cur + 1) % modes.length] });
  },
};
$("btnEstop").onclick = act.estop;
$("btnReset").onclick = act.reset;
$("btnAuto").onclick = act.auto;
$("bStopMusic").onclick = act.stopMusic;
$("cCenter").onclick = act.camCenter;
$("cLine").onclick = act.camLine;
$("cSave").onclick = () => send({ t: "cam_save_line" });
$("cSetCenter").onclick = () => send({ t: "cam_set_center" });
$("btnHelp").onclick = () => $("help").showModal();
$("btnTake").onclick = () => send({ t: "take_control" });
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) b.blur();
});
// A dropdown / checkbox / slider that keeps focus would swallow W A S D: give the keyboard back once it is used.
document.addEventListener("change", (e) => {
  const t = e.target;
  if (t && (t.tagName === "SELECT" || t.type === "checkbox" || t.type === "range")) t.blur();
});
$("sPan").oninput = () => send({ t: "cam", pan: +$("sPan").value, tilt: +$("sTilt").value });
$("sTilt").oninput = () => send({ t: "cam", pan: +$("sPan").value, tilt: +$("sTilt").value });
document.querySelectorAll('input[type=range]').forEach((r) => r.addEventListener("pointerup", () => r.blur()));

function buildSwatches(colors) {
  const root = $("swatches");
  root.innerHTML = "";
  for (const c of colors) {
    const b = document.createElement("button");
    b.dataset.c = c; b.title = c; b.style.setProperty("--c", COLORS[c] || c);
    b.onclick = () => send({ t: "led", mode: "solid", color: c });
    root.appendChild(b);
  }
}
function buildLedModes(modes) {
  const root = $("ledModes");
  root.innerHTML = "";
  for (const m of modes) {
    const b = document.createElement("button");
    b.dataset.m = m; b.textContent = m === "auto" ? "Auto (status)" : m[0].toUpperCase() + m.slice(1);
    b.onclick = () => send({ t: "led", mode: m });
    root.appendChild(b);
  }
}
function buildSongs(songs) {
  const root = $("songs");
  root.innerHTML = "";
  for (const s of songs) {
    const b = document.createElement("button");
    b.dataset.name = s; b.textContent = s;
    b.onclick = () => send({ t: "song", name: s });
    root.appendChild(b);
  }
}

/* horn button (hold to keep honking) */
let hornTimer = null;
const hb = $("btnHorn");
const stopHorn = () => { clearInterval(hornTimer); hornTimer = null; hb.classList.remove("held"); };
hb.addEventListener("pointerdown", (e) => {
  hb.setPointerCapture(e.pointerId); hb.classList.add("held");
  act.horn();
  hornTimer = setInterval(act.horn, 330);
});
["pointerup", "pointercancel"].forEach((ev) => hb.addEventListener(ev, stopHorn));

/* kart mode: arcade racing sounds, music and lights */
$("kartToggle").onchange = () => send({ t: "kart", on: $("kartToggle").checked });
let kartCountShown = "";
function updateKart(k) {
  if (!k) return;
  $("kartToggle").checked = k.active;                       // the server switches it off on the emergency stop
  document.body.classList.toggle("kart-on", k.active);
  $("hKart").hidden = !k.active;
  $("hKart").textContent = k.charge === 2 ? "KART \u00b7 ORANGE SPARKS" : k.charge === 1 ? "KART \u00b7 BLUE SPARKS" : "KART";
  $("hKart").dataset.charge = k.charge;
  const el = $("kartCount");
  if (k.count !== kartCountShown) {                         // restart the pop animation for each new number
    kartCountShown = k.count;
    el.textContent = k.count;
    el.classList.remove("pop"); void el.offsetWidth;
    if (k.count) el.classList.add("pop");
  }
}

/* nitro button (hold) */
let nitroBtn = false;
const nb = $("btnNitro");
nb.addEventListener("pointerdown", (e) => { nitroBtn = true; nb.setPointerCapture(e.pointerId); nb.classList.add("held"); });
["pointerup", "pointercancel"].forEach((ev) => nb.addEventListener(ev, () => { nitroBtn = false; nb.classList.remove("held"); }));

/* ------------------------------------------------------------ camera pad */
const pad = $("pad"), pctx = pad.getContext("2d");
let padDrag = false;
function padSize() {
  const dpr = window.devicePixelRatio || 1, s = pad.clientWidth;
  if (pad.width !== s * dpr) { pad.width = s * dpr; pad.height = s * dpr; }
  return [s, dpr];
}
function drawPad() {
  const [s, dpr] = padSize();
  pctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  pctx.clearRect(0, 0, s, s);
  pctx.strokeStyle = "#1f2b45"; pctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    pctx.beginPath(); pctx.moveTo(i * s / 4, 0); pctx.lineTo(i * s / 4, s); pctx.moveTo(0, i * s / 4); pctx.lineTo(s, i * s / 4); pctx.stroke();
  }
  pctx.strokeStyle = "#33456b"; pctx.beginPath(); pctx.moveTo(s / 2, 0); pctx.lineTo(s / 2, s); pctx.moveTo(0, s / 2); pctx.lineTo(s, s / 2); pctx.stroke();
  if (!snap || cfg.cam_pan_min === undefined) return;
  const m = padMap();
  const x = (0.5 + (snap.cam.pan - m.cp) / (2 * m.hp)) * s;
  const y = (0.5 - (snap.cam.tilt - m.ct) / (2 * m.ht)) * s;
  const g = pctx.createRadialGradient(x, y, 0, x, y, 22);
  g.addColorStop(0, "#38e1ff55"); g.addColorStop(1, "#38e1ff00");
  pctx.fillStyle = g; pctx.fillRect(x - 22, y - 22, 44, 44);
  pctx.fillStyle = "#38e1ff"; pctx.beginPath(); pctx.arc(x, y, 6, 0, 7); pctx.fill();
  pctx.strokeStyle = "#fff"; pctx.lineWidth = 2; pctx.beginPath(); pctx.arc(x, y, 9, 0, 7); pctx.stroke();
}
// The middle of the pad is the saved camera centre; the pad spans the larger side of the allowed range.
function padMap() {
  const cp = cfg.cam_center_pan, ct = cfg.cam_center_tilt;
  return { cp, ct,
    hp: Math.max(cp - cfg.cam_pan_min, cfg.cam_pan_max - cp, 1),
    ht: Math.max(ct - cfg.cam_tilt_min, cfg.cam_tilt_max - ct, 1) };
}
function padMove(e) {
  const r = pad.getBoundingClientRect(), m = padMap();
  const fx = clamp((e.clientX - r.left) / r.width, 0, 1), fy = clamp((e.clientY - r.top) / r.height, 0, 1);
  send({ t: "cam", pan: m.cp + (fx - 0.5) * 2 * m.hp, tilt: m.ct + (0.5 - fy) * 2 * m.ht });
}
pad.addEventListener("pointerdown", (e) => { padDrag = true; pad.setPointerCapture(e.pointerId); padMove(e); });
pad.addEventListener("pointermove", (e) => { if (padDrag) padMove(e); });
["pointerup", "pointercancel"].forEach((ev) => pad.addEventListener(ev, () => { padDrag = false; }));

/* ------------------------------------------------------------ path planner (top view of what the pilot decided) */
const plan = $("planCanvas"), plctx = plan.getContext("2d");
const PLAN_FWD = 0.8, PLAN_SIDE = 0.45;     // metres shown ahead / to each side
function drawPlan(p, auto) {
  const dpr = window.devicePixelRatio || 1, w = plan.clientWidth, h = plan.clientHeight;
  if (plan.width !== w * dpr) { plan.width = w * dpr; plan.height = h * dpr; }
  plctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  plctx.clearRect(0, 0, w, h);
  const sc = Math.min(h / (PLAN_FWD + 0.08), w / (2 * PLAN_SIDE));
  const X = (x) => w / 2 + x * sc, Y = (z) => h - 14 - z * sc;
  plctx.strokeStyle = "#1c2840"; plctx.fillStyle = "#566384"; plctx.font = "11px ui-monospace, monospace"; plctx.lineWidth = 1;
  for (const z of [0.2, 0.4, 0.6, 0.8]) {
    plctx.beginPath(); plctx.arc(X(0), Y(0), z * sc, Math.PI * 1.12, Math.PI * 1.88); plctx.stroke();
    plctx.fillText(Math.round(z * 100) + " cm", X(0) + 4, Y(z) + 12);
  }
  plctx.beginPath(); plctx.moveTo(X(0), Y(0)); plctx.lineTo(X(0), Y(PLAN_FWD)); plctx.stroke();
  const tag = $("planTag");
  const has = p && p.path && p.path.length;
  tag.classList.toggle("on", !!has);
  tag.textContent = has ? "planning" : auto ? "no plan (searching)" : "autopilot off";
  // the car: two front wheels at the camera, free rear wheel
  // (with a steering servo the origin is the rear wheel and the front axle, with the camera, is `shift` ahead of it)
  const sh = (p && p.shift) || 0;
  plctx.fillStyle = "#cfe0ff"; plctx.strokeStyle = "#cfe0ff"; plctx.lineWidth = 2;
  plctx.fillRect(X(-0.075) - 3, Y(sh) - 4, 6, 11); plctx.fillRect(X(0.075) - 3, Y(sh) - 4, 6, 11);
  plctx.fillRect(X(-0.075), Y(sh), X(0.075) - X(-0.075), 2);
  if (sh > 0) {
    plctx.beginPath(); plctx.moveTo(X(0), Y(sh)); plctx.lineTo(X(0), Y(0)); plctx.stroke();
    plctx.beginPath(); plctx.arc(X(0), Y(0), 4, 0, 7); plctx.fill();
  }
  if (!has) { for (const id of ["pLook", "pCurv", "pSpeed", "pLimit", "pPlanLat"]) $(id).textContent = "--"; return; }
  // the path ahead
  plctx.strokeStyle = "#e8eefc"; plctx.lineWidth = 7; plctx.lineCap = "round"; plctx.globalAlpha = 0.25;
  plctx.beginPath(); p.path.forEach(([x, z], i) => (i ? plctx.lineTo(X(x), Y(z)) : plctx.moveTo(X(x), Y(z)))); plctx.stroke();
  plctx.globalAlpha = 1; plctx.lineWidth = 2; plctx.strokeStyle = "#38e1ff";
  plctx.beginPath(); p.path.forEach(([x, z], i) => (i ? plctx.lineTo(X(x), Y(z)) : plctx.moveTo(X(x), Y(z)))); plctx.stroke();
  // look-ahead circle, the target on it, and the arc the car is driving to reach it
  const [tx, tz] = p.target;
  plctx.setLineDash([4, 4]); plctx.strokeStyle = "#d65cff88"; plctx.lineWidth = 1;
  plctx.beginPath(); plctx.arc(X(0), Y(0), p.look * sc, Math.PI * 1.1, Math.PI * 1.9); plctx.stroke(); plctx.setLineDash([]);
  plctx.strokeStyle = "#3ddc97"; plctx.lineWidth = 3;
  plctx.beginPath(); plctx.moveTo(X(0), Y(0));
  const k = p.kappa;
  for (let s = 0.02; s <= Math.hypot(tx, tz) * 1.05; s += 0.02) {     // points on the circle of curvature k
    const ang = k * s;
    const x = Math.abs(k) < 1e-3 ? 0 : (1 - Math.cos(ang)) / k, z = Math.abs(k) < 1e-3 ? s : Math.sin(ang) / k;
    plctx.lineTo(X(x), Y(z));
  }
  plctx.stroke();
  plctx.fillStyle = "#d65cff"; plctx.beginPath(); plctx.arc(X(tx), Y(tz), 6, 0, 7); plctx.fill();
  plctx.strokeStyle = "#fff"; plctx.lineWidth = 2; plctx.beginPath(); plctx.arc(X(tx), Y(tz), 9, 0, 7); plctx.stroke();
  $("pLook").textContent = Math.round(p.look * 100) + " cm";
  $("pCurv").textContent = (p.kappa > 0 ? "+" : "") + p.kappa.toFixed(2) + " /m";
  $("pSpeed").textContent = p.v.toFixed(2) + " m/s";
  $("pLimit").textContent = p.limit;
  $("pPlanLat").textContent = p.latency + " ms";
}

/* ------------------------------------------------------------ camera calibration: see calib.js ([B]) */
$("btnRings").onclick = () => { setParam("show_rings", !cfg.show_rings); syncCfg(); };
/* ------------------------------------------------------------ chart */
const chart = $("chart"), cctx = chart.getContext("2d");
const hist = { err: [], steer: [], speed: [] };
const HIST_N = 200;
function pushChart(err, steer, speed) {
  hist.err.push(err); hist.steer.push(steer); hist.speed.push(speed);
  for (const k in hist) if (hist[k].length > HIST_N) hist[k].shift();
}
function drawChart() {
  const dpr = window.devicePixelRatio || 1, w = chart.clientWidth, h = chart.clientHeight;
  if (chart.width !== w * dpr) { chart.width = w * dpr; chart.height = h * dpr; }
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  cctx.clearRect(0, 0, w, h);
  cctx.strokeStyle = "#1c2840"; cctx.lineWidth = 1;
  for (const f of [0.25, 0.5, 0.75]) { cctx.beginPath(); cctx.moveTo(0, h * f); cctx.lineTo(w, h * f); cctx.stroke(); }
  cctx.strokeStyle = "#2c3d60"; cctx.beginPath(); cctx.moveTo(0, h / 2); cctx.lineTo(w, h / 2); cctx.stroke();
  const line = (arr, color) => {
    cctx.strokeStyle = color; cctx.lineWidth = 2; cctx.beginPath();
    let pen = false;
    arr.forEach((v, i) => {
      if (v === null) { pen = false; return; }
      const x = i / (HIST_N - 1) * w, y = h / 2 - clamp(v, -1, 1) * (h / 2 - 6);
      if (!pen) { cctx.moveTo(x, y); pen = true; } else cctx.lineTo(x, y);
    });
    cctx.stroke();
  };
  line(hist.speed, "#3ddc97"); line(hist.steer, "#d65cff"); line(hist.err, "#38e1ff");
  requestAnimationFrame(drawChart);
}
requestAnimationFrame(drawChart);

/* ------------------------------------------------------------ input: keyboard + gamepad */
const keys = new Set();
let kbSteer = 0, lastCamSent = false, prevButtons = [];

function typing(e) {
  const t = e.target;
  return t.tagName === "SELECT" || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && t.type !== "range" && t.type !== "checkbox");
}
window.addEventListener("keydown", (e) => {
  // the emergency stop works everywhere, also with a dialog open (not while typing a space in a text box)
  // (a space means nothing in a number box, e.g. the calibration dialog's first field, which gets the focus)
  if (e.code === "Space" && (!typing(e) || e.target.type === "number")) {
    e.preventDefault();
    if (!e.repeat) act.estop();
    return;
  }
  if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest && e.target.closest("dialog")) return;
  const c = e.code;
  if (["Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(c)) e.preventDefault();
  if (e.repeat) return;
  keys.add(c);
  switch (c) {
    case "KeyR": act.reset(); break;
    case "KeyN": send({ t: "session_mark" }); break;
    case "KeyP": act.auto(); break;
    case "KeyH": act.horn(); break;
    case "KeyM": act.stopMusic(); break;
    case "KeyC": act.camCenter(); break;
    case "KeyL": act.camLine(); break;
    case "KeyF": toggleFullscreen(); break;
    case "BracketLeft": act.speedStep(-5); break;
    case "BracketRight": act.speedStep(5); break;
    case "Digit1": setView("raw"); break;
    case "Digit2": setView("overlay"); break;
    case "Digit3": setView("mask"); break;
    case "Digit4": setView("pipeline"); break;
    case "Slash": if (e.shiftKey) $("help").showModal(); break;
  }
});
window.addEventListener("keyup", (e) => {
  keys.delete(e.code);
  if (e.code === "Space") e.preventDefault();   // stop a focused button from "clicking"
});
window.addEventListener("blur", () => keys.clear());
document.addEventListener("visibilitychange", () => { if (document.hidden) { keys.clear(); sendDrive(0, 0, false, false); } });

function gamepad() {
  const list = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const g of list) if (g && g.connected) return g;
  return null;
}
function rumble() {
  const g = gamepad();
  if (g && g.vibrationActuator) g.vibrationActuator.playEffect("dual-rumble", { duration: 350, weakMagnitude: 0.8, strongMagnitude: 1 }).catch(() => {});
}
const dz = (v, d = 0.1) => Math.abs(v) < d ? 0 : Math.sign(v) * (Math.abs(v) - d) / (1 - d);
function sendDrive(throttle, steer, nitro, diff = false) { send({ t: "drive", throttle, steer, nitro, diff }); }

let lastLoop = performance.now();
function loop() {
  const now = performance.now(), dt = Math.min((now - lastLoop) / 1000, 0.1);
  lastLoop = now;

  // keyboard
  const kbThrottle = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
  const tgt = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
  const rate = tgt === 0 ? 9 : 5.5;
  kbSteer += clamp(tgt - kbSteer, -rate * dt, rate * dt);
  let throttle = kbThrottle, steer = kbSteer;
  let nitro = keys.has("ShiftLeft") || keys.has("ShiftRight") || nitroBtn;
  let diff = keys.has("KeyX");        // hold X: differential steering on top of the servo (drift turn)
  let dpan = ((keys.has("ArrowRight") ? 1 : 0) - (keys.has("ArrowLeft") ? 1 : 0)) * 70;
  let dtilt = ((keys.has("ArrowUp") ? 1 : 0) - (keys.has("ArrowDown") ? 1 : 0)) * 70;

  // gamepad (overrides the keyboard while it is being used)
  const g = gamepad();
  if (g) {
    setPill("pPad", "ok", g.id.replace(/\(.*\)/, "").replace(/Vendor.*/i, "").trim().slice(0, 22) || "Gamepad");
    const b = (i) => (g.buttons[i] ? g.buttons[i].value : 0);
    const gpThrottle = b(7) - b(6);
    const gpSteer = Math.sign(g.axes[0]) * Math.pow(Math.abs(dz(g.axes[0], 0.08)), 1.5);
    if (Math.abs(gpThrottle) > 0.02) throttle = gpThrottle;
    if (Math.abs(gpSteer) > 0.01) steer = gpSteer;
    nitro = nitro || b(5) > 0.5;
    diff = diff || b(0) > 0.5;        // hold Cross (X): differential steering
    const rx = dz(g.axes[2] || 0, 0.15), ry = dz(g.axes[3] || 0, 0.15);
    if (rx) dpan = rx * 100;
    if (ry) dtilt = -ry * 100;
    const pressed = g.buttons.map((x) => x.pressed);
    const edge = (i) => pressed[i] && !prevButtons[i];
    if (edge(3)) act.auto();
    if (edge(1)) act.estop();
    if (edge(9)) act.reset();
    if (edge(4)) act.horn();          // L1
    if (edge(2)) act.stopMusic();
    if (edge(8)) act.camLine();
    if (edge(11)) act.camCenter();
    if (edge(12)) act.speedStep(5);
    if (edge(13)) act.speedStep(-5);
    if (edge(14)) act.nextView(-1);
    if (edge(15)) act.nextView(1);
    if (edge(17)) act.nextLed();
    prevButtons = pressed;
  } else {
    setPill("pPad", "", "No gamepad");
    prevButtons = [];
  }

  sendDrive(+throttle.toFixed(3), +steer.toFixed(3), nitro, diff);
  if (dpan || dtilt) { send({ t: "cam_rate", dpan, dtilt }); lastCamSent = true; }
  else if (lastCamSent) { send({ t: "cam_rate", dpan: 0, dtilt: 0 }); lastCamSent = false; }
}
setInterval(loop, 40);

window.addEventListener("gamepadconnected", (e) => toast("Controller connected: " + e.gamepad.id.slice(0, 40)));
window.addEventListener("gamepaddisconnected", () => toast("Controller disconnected", "warn"));

/* ------------------------------------------------------------ what the other scripts can use
   (calib.js, autopilot.js, sessions.js are loaded after this file) */
window.send = send;
window.$ = $;
window.toast = toast;
window.setParam = setParam;
window.G7 = {
  send, $, toast, setParam, syncCfg, setView, esc, clamp,
  on(kind, fn) { (hooks[kind] = hooks[kind] || []).push(fn); },
  get cfg() { return cfg; },
  get snap() { return snap; },
  get params() { return params; },
  get myId() { return myId; },
  get view() { return view; },
  get health() { return health; },
  set health(h) { health = h; },
};

connect();
})();
