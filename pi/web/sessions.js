/* Sessions card [D]: the autopilot runs recorded on the car (car/session_log.py), to download and send for analysis.
   Uses the globals of app.js (G7.on, send, setParam, toast). */
(() => {
"use strict";
const G = window.G7;
if (!G) { console.error("sessions.js: app.js must be loaded first"); return; }
const $ = G.$;

const END = {
  end_of_line: ["end of line", "ok"], user: ["stopped by you", ""], line_lost: ["line lost", "bad"],
  estop: ["emergency stop", "bad"], link_lost: ["link lost", "warn"], shutdown: ["server stopped", "warn"],
  other: ["switched off", ""], recording: ["recording", "rec"], incomplete: ["not finished", "warn"],
  unfinished: ["not finished (crash / power cut?)", "warn"],   // [R] recovered by the recorder at the next start
};
let lastFinished = null, lastActive = null, loading = false;

function fmtDur(s) {
  if (s === null || s === undefined) return "--";
  s = Math.round(s);
  return s >= 60 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}
function fmtStart(x) {   // "2026-11-17T14:40:27" or "20261117-144027"
  const m = /^(\d{4})-?(\d{2})-?(\d{2})[T-](\d{2}):?(\d{2}):?(\d{2})/.exec(x || "");
  if (!m) return x || "?";
  const d = new Date(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6]);
  const today = new Date().toDateString() === d.toDateString();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return today ? time : `${d.toLocaleDateString([], { day: "numeric", month: "short" })} ${time}`;
}

function render(list) {
  const ul = $("sessList");
  ul.innerHTML = "";
  if (!list.length) {
    ul.innerHTML = `<li class="sess-empty">No runs recorded yet. Engage the autopilot to record one.</li>`;
    $("sessAll").classList.add("disabled");
    return;
  }
  $("sessAll").classList.toggle("disabled", !list.some((s) => !s.active));
  for (const s of list.slice(0, 30)) {
    const [endText, endCls] = END[s.end_reason] || [s.end_reason || "?", ""];
    const li = document.createElement("li");
    li.className = "sess-item" + (s.active ? " active" : "");
    const model = (s.model ? `${s.model}${s.safety !== null && s.safety !== undefined ? " s" + s.safety : ""}` : "?")
      + (s.preset ? ` · ${s.preset}` : "");     // [U] test preset the run started with
    const facts = [];
    if (s.mean_speed_pct !== undefined && s.mean_speed_pct !== null) facts.push(`mean ${s.mean_speed_pct}%`);
    if (s.max_abs_offset_cm !== undefined && s.max_abs_offset_cm !== null) facts.push(`max off ${s.max_abs_offset_cm} cm`);
    if (s.frames_dropped) facts.push(`${s.frames_dropped} frames dropped`);
    facts.push(`${s.size_mb} MB`);
    li.innerHTML = `
      <div class="sess-main">
        <b class="sess-when">${G.esc(fmtStart(s.start))}</b>
        <span class="sess-model">${G.esc(model)}</span>
        <span class="sess-dur mono">${s.active ? "now" : fmtDur(s.duration_s)}</span>
        <span class="badge ${endCls}" title="${G.esc(s.end_text || "")}">${G.esc(endText)}</span>
      </div>
      <div class="sess-sub">${G.esc(facts.join(", "))}</div>
      <div class="sess-btns">
        ${s.active ? "" : `<a class="mini" href="/api/sessions/${encodeURIComponent(s.name)}/download" download title="Download ${G.esc(s.name)}.zip">Download</a>
        <button class="mini danger" data-del="${G.esc(s.name)}" title="Delete this run from the car">Delete</button>`}
      </div>`;
    li.title = s.name;
    ul.appendChild(li);
  }
}

async function refresh() {
  if (loading) return;
  loading = true;
  try {
    const r = await fetch("/api/sessions", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const data = await r.json();
    render(data.sessions || []);
    const free = data.free_mb;
    $("sessCard").dataset.lowDisk = free !== null && free !== undefined && free < ((G.cfg.session_min_free_mb || 300) * 1.5) ? "1" : "";
    $("sessFree").textContent = free === null || free === undefined ? "" : `${(free / 1000).toFixed(1)} GB free on the car`;
  } catch (e) {
    $("sessList").innerHTML = `<li class="sess-empty">Could not load the list (${G.esc(e.message || e)}). Is the car connected?</li>`;
  } finally {
    loading = false;
  }
}

$("sessList").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-del]");
  if (!b) return;
  const name = b.dataset.del;
  if (!confirm(`Delete the run ${name} from the car? This cannot be undone.`)) return;
  const r = await fetch(`/api/sessions/${encodeURIComponent(name)}`, { method: "DELETE" });
  if (r.ok) G.toast("Run deleted.");
  else G.toast(`Could not delete: ${(await r.json().catch(() => ({}))).detail || r.status}`, "warn");
  refresh();
});
$("sessRefresh").onclick = refresh;
$("sessAll").addEventListener("click", (e) => {
  if ($("sessAll").classList.contains("disabled")) { e.preventDefault(); G.toast("No finished run to download yet.", "warn"); }
});
$("sessMark").onclick = () => G.send({ t: "session_mark" });
$("sessAuto").onchange = () => { G.setParam("session_record", $("sessAuto").checked); G.syncCfg(); };

G.on("cfg", (cfg) => {
  if (cfg.session_record !== undefined && document.activeElement !== $("sessAuto")) $("sessAuto").checked = !!cfg.session_record;
});
G.on("hello", () => refresh());
G.on("state", (m) => {
  const s = m.session;
  if (!s) { $("sessTag").textContent = "not available"; return; }
  const a = s.active;
  $("sessLive").hidden = !a;
  $("sessCard").classList.toggle("recording", !!a);
  if (a) {
    $("sessLiveTxt").textContent = `${fmtDur(a.secs)}, ${a.frames} frames` + (a.dropped ? `, ${a.dropped} dropped` : "")
      + (a.note ? ` (${a.note})` : !a.video ? " (no video)" : "");
  }
  $("sessTag").textContent = a ? "recording" : s.on ? "records on engage" : "off";
  $("sessTag").dataset.state = a ? "rec" : s.on ? "on" : "off";
  const name = a ? a.name : null;
  if (s.finished !== lastFinished || name !== lastActive) {   // a run started or ended: reload the list
    const first = lastFinished === null;
    if (!first && s.finished !== lastFinished && s.last) {
      const [txt] = END[s.last.end_reason] || [s.last.end_reason];
      G.toast(`Run saved (${fmtDur(s.last.duration_s)}, ${txt}). Download it from the Sessions card.`);
    }
    lastFinished = s.finished; lastActive = name;
    refresh();
  }
});
setInterval(() => { if (!document.hidden) refresh(); }, 30000);
})();
