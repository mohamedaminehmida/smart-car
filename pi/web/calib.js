/* Guided camera calibration ([B], November 2026): the dialog #calibDlg, the D1 / D2 lines, the "camera not
   calibrated" chip. The work is done on the car (car/calibration.py); this file sends calib_* messages and shows
   the state it gets back in every "state" message (m.calib). Uses the globals app.js exposes (window.G7). */
(() => {
"use strict";
const G = window.G7;
const $ = G.$;
const STEPS = ["height", "pitch_fov", "tilt_gain", "straight", "pan_gain", "lag", "verify"];
const BIT = { height: 1, pitch_fov: 2, straight: 4, tilt_gain: 8, pan_gain: 16, lag: 32, verify: 64 };
const AUTO = new Set(["pitch_fov", "tilt_gain", "straight", "pan_gain", "lag", "verify"]);
let cur = 0;                 // index in STEPS
let skipped = new Set();
let clicking = null;         // { dist: [cm...], marks: [{u, v, d_cm}] } while the user clicks the strips
let calibState = null;       // last m.calib
let marksOn = false;         // orange D1 / D2 lines on the camera views (also when the dialog is closed)
try { marksOn = localStorage.getItem("marksOn") === "1"; } catch (e) {}
try { for (const id of ["cD1", "cD2"]) { const v = localStorage.getItem(id); if (v) $(id).value = v; } } catch (e) {}

const dlg = $("calibDlg");
const fmt = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? "--" : (+x).toFixed(d);
const sgn = (x, d = 1) => (x === null || x === undefined) ? "--" : (x > 0 ? "+" : "") + (+x).toFixed(d);

/* ------------------------------------------------------------ D1 / D2 lines */
function markValues() {
  const two = $("cTwo").checked;
  return [+$("cD1").value, two ? +$("cD2").value : null].filter((x) => x >= 10 && x <= 150);
}
function pushMarks() {
  const show = marksOn || clicking || (dlg.open && $("cShow").checked);
  G.send({ t: "ring_marks", d_cm: show ? markValues() : [] });
  $("btnMarks").setAttribute("aria-pressed", String(!!marksOn));
  try { localStorage.setItem("cD1", $("cD1").value); localStorage.setItem("cD2", $("cD2").value); } catch (e) {}
}
function setMarksOn(on) {
  marksOn = on;
  try { localStorage.setItem("marksOn", on ? "1" : "0"); } catch (e) {}
  pushMarks();
}
$("btnMarks").onclick = () => setMarksOn(!marksOn);
$("cShow").onchange = () => setMarksOn($("cShow").checked);
for (const id of ["cD1", "cD2", "cTwo"]) $(id).addEventListener("input", pushMarks);
document.addEventListener("g7:hello", () => { if (marksOn) pushMarks(); });   // the server forgot them

/* ------------------------------------------------------------ open / close */
function openDialog() {
  const cfg = G.cfg;
  $("cH").value = cfg.cam_height_cm !== undefined ? cfg.cam_height_cm : 12;
  $("cArmL").value = cfg.cam_lens_arm_cm !== undefined ? cfg.cam_lens_arm_cm : 2;
  $("cArmP").value = cfg.cam_pan_arm_cm !== undefined ? cfg.cam_pan_arm_cm : 0;
  $("cShow").checked = true; marksOn = true;
  $("calibPreview").src = `/stream/raw?_=${Date.now()}`;
  // start at the first step not done yet
  const done = cfg.cam_calib_done || 0;
  const first = STEPS.findIndex((s) => !(done & BIT[s]));
  cur = first < 0 ? STEPS.length - 1 : first;
  skipped = new Set();
  dlg.showModal();
  G.send({ t: "calib_open" });
  pushMarks();
  render();
}
$("btnCalibCam").onclick = openDialog;
$("hCalib").onclick = openDialog;
$("cCancel").onclick = () => dlg.close();
dlg.addEventListener("close", () => {
  stopClicking();
  G.send({ t: "calib_close" });
  $("calibPreview").removeAttribute("src");
  pushMarks();
});
dlg.addEventListener("cancel", (e) => { if (clicking) { e.preventDefault(); stopClicking(); } });   // Esc

/* ------------------------------------------------------------ steps */
function step() { return STEPS[cur]; }
function go(i) { cur = Math.max(0, Math.min(STEPS.length - 1, i)); stopClicking(); render(); }
$("calSteps").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li) go(STEPS.indexOf(li.dataset.step));
});
$("calBack").onclick = () => go(cur - 1);
$("calSkip").onclick = () => { skipped.add(step()); go(cur + 1); };
$("calReset").onclick = () => G.send({ t: "calib_reset", step: step() });
$("calRun").onclick = () => {
  const s = step();
  if (calibState && calibState.step) { G.send({ t: "calib_cancel" }); return; }
  if (s === "height") {
    const H = +$("cH").value, L = +$("cArmL").value, P = +$("cArmP").value;
    if (!(H >= 3 && H <= 40)) { G.toast("Lens height: 3-40 cm, from the floor to the middle of the lens.", "warn"); return; }
    if (L >= 0 && L <= 6) G.setParam("cam_lens_arm_cm", L);
    if (P >= -3 && P <= 5) G.setParam("cam_pan_arm_cm", P);
    // the lever arms first, so the height is stored for the reference pose with them
    setTimeout(() => G.send({ t: "calib_height", cm: H }), 350);
    return;
  }
  const D1 = +$("cD1").value, D2 = +$("cD2").value;
  if ((s === "pitch_fov" || s === "tilt_gain") && !(D1 >= 10 && D2 > D1 && D2 <= 150)) {
    G.toast("Check the distances: 10-150 cm, D2 farther than D1.", "warn");
    return;
  }
  G.send({ t: "calib_run", step: s, d1_cm: D1, d2_cm: D2 });
};

/* clicking the strips in the live picture (fallback for step 2) */
function stopClicking() {
  if (!clicking) return;
  clicking = null;
  $("calibPreview").classList.remove("picking");
  pushMarks();
  render();
}
$("cStart").onclick = () => {
  const D1 = +$("cD1").value, D2 = +$("cD2").value, two = $("cTwo").checked;
  if (!(D1 >= 10 && D1 <= 150) || (two && !(D2 > D1 && D2 <= 150))) {
    G.toast("Check the distances: 10-150 cm, D2 farther than D1.", "warn");
    return;
  }
  clicking = { dist: two ? [D1, D2] : [D1], marks: [] };
  $("calibPreview").classList.add("picking");
  pushMarks();
  render();
};
$("calibPreview").addEventListener("click", (e) => {
  if (!clicking) return;
  const img = $("calibPreview"), r = img.getBoundingClientRect();
  const nw = img.naturalWidth || 640, nh = img.naturalHeight || 480;
  const sc = Math.min(r.width / nw, r.height / nh), dw = nw * sc, dh = nh * sc;
  const u = (e.clientX - (r.left + (r.width - dw) / 2)) / dw, v = (e.clientY - (r.top + (r.height - dh) / 2)) / dh;
  if (u < 0 || u > 1 || v < 0 || v > 1) return;
  clicking.marks.push({ u, v, d_cm: clicking.dist[clicking.marks.length] });
  if (clicking.marks.length < clicking.dist.length) { render(); return; }
  G.send({ t: "calib_click", marks: clicking.marks });
  stopClicking();
});

/* head buttons inside the dialog (the main pad is behind it) */
$("calPad").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.p) { G.send({ t: "cam_preset", name: b.dataset.p }); return; }
  const snap = G.snap;
  if (!snap) return;
  const [axis, d] = b.dataset.d.split(",");
  const pan = snap.cam.pan + (axis === "pan" ? +d : 0), tilt = snap.cam.tilt + (axis === "tilt" ? +d : 0);
  G.send({ t: "cam", pan, tilt });
});
$("calCheckReset").onclick = () => G.send({ t: "calib_live_reset" });

/* ------------------------------------------------------------ rendering */
function resultText(s, r, cfg) {
  if (!r) return "";
  switch (s) {
    case "height": return `Lens height ${fmt(r.cm)} cm saved.`;
    case "pitch_fov": return `Tilt ${fmt(r.pitch)}° below horizontal, field of view ${fmt(r.fov, 0)}°, at tilt servo ${fmt(r.tilt, 0)}° `
      + `(${r.source}, ${r.strips} strip${r.strips > 1 ? "s" : ""}).`;
    case "tilt_gain": return `Gain ${sgn(r.gain, 2)}° of camera pitch per servo degree (${r.points} tilts, fit within ${fmt(r.residual_deg, 2)}°). `
      + `Pitch at the calibration tilt: ${fmt(r.pitch_at_calib)}° (step 2 said ${fmt(r.pitch_stored)}°).`;
    case "straight": return `Straight ahead = pan ${fmt(r.pan)}° (left over ${fmt(r.residual_deg, 2)}°). The tape is ${fmt(Math.abs(r.tape_x_cm))} cm `
      + `${r.tape_x_cm > 0 ? "right" : "left"} of the lens.`;
    case "pan_gain": return `Gain ${sgn(r.gain, 2)}° of camera yaw per servo degree (fit within ${fmt(r.residual_deg, 2)}°); straight ahead = pan ${fmt(r.straight_pan)}°.`;
    case "lag": return `Servo lag ${fmt(r.lag_s * 1000, 0)} ms (runs: ${r.runs.map((x) => fmt(x * 1000, 0)).join(", ")} ms).`;
    case "verify": return `Tape moved ${fmt(r.spread_cm)} cm and ${fmt(r.spread_deg)}° over ${r.poses.length} head poses `
      + `(good: under 1.5 cm / 3°). Width ${fmt(r.width_cm)} cm for a ${fmt(r.tape_cm)} cm tape. ${r.ok ? "Calibration is good." : "Redo the gains."}`;
  }
  return "";
}

function render() {
  const cfg = G.cfg, c = calibState || {};
  const done = c.done !== undefined ? c.done : (cfg.cam_calib_done || 0);
  const s = step();
  document.querySelectorAll("#calSteps li").forEach((li) => {
    const k = li.dataset.step;
    li.classList.toggle("on", k === s);
    li.classList.toggle("done", !!(done & BIT[k]));
    li.classList.toggle("skipped", skipped.has(k) && !(done & BIT[k]));
    li.classList.toggle("busy", c.step === k);
  });
  document.querySelectorAll("#calibDlg .cal-panel").forEach((p) => { p.hidden = p.dataset.step !== s; });
  const running = !!c.step;
  $("calRun").textContent = running ? "Cancel" : s === "height" ? "Save" : (done & BIT[s]) ? "Run again" : "Run";
  $("calRun").classList.toggle("danger", running);
  $("calBack").disabled = cur === 0 || running;
  $("calSkip").disabled = cur === STEPS.length - 1 || running;
  $("calReset").disabled = running || !(done & BIT[s]) || s === "height" || s === "pitch_fov" || s === "verify";
  $("cStart").disabled = running;
  $("cStart").textContent = clicking ? `Click strip ${clicking.marks.length + 1} (${clicking.dist[clicking.marks.length]} cm) in the picture - Esc to stop`
    : "Click the strips";
  // status line: what runs now, the last error, or this step's result
  let msg = "", cls = "";
  if (running) msg = `${c.step}: ${c.phase}...`;
  else if (c.error && c.error.startsWith(s)) { msg = c.error.slice(s.length + 2); cls = "bad"; }
  else if (c.results && c.results[s]) { msg = resultText(s, c.results[s], cfg); cls = s === "verify" && !c.results[s].ok ? "bad" : "ok"; }
  else if (done & BIT[s]) msg = "Done earlier (the values are saved).";
  else if (skipped.has(s)) msg = "Skipped: the default value is kept.";
  $("calMsg").textContent = msg;
  $("calStatus").className = "cal-status " + cls;
  $("calBar").style.width = (running ? Math.round((c.progress || 0) * 100) : 0) + "%";
  renderLive(c.live || {}, cfg);
}

function renderLive(live, cfg) {
  const t = live.tape;
  $("calPose").textContent = live.yaw !== undefined ? `camera yaw ${sgn(live.yaw)}° · pitch ${fmt(live.pitch)}°` : "";
  const strips = (live.strips || []).filter((x) => x.z_cm !== null).map((x) => `${fmt(x.z_cm)}`).join(" / ");
  const lines = [];
  lines.push(t ? `tape: ${sgn(t.x30_cm)} cm at 30 cm, angle ${sgn(t.heading)}°` + (t.width_cm ? `, width ${fmt(t.width_cm)} cm` : "")
               : "tape: not seen");
  lines.push(strips ? `strips found at ${strips} cm` : "strips: none found");
  $("calLive").textContent = lines.join("\n");
  if (step() === "verify") {
    const tape = +cfg.tape_width_cm || 5;
    $("calCheck").innerHTML = t
      ? `<div>offset at 30 cm <b>${sgn(t.x30_cm)} cm</b> &middot; angle <b>${sgn(t.heading)}°</b></div>`
        + `<div>moved over the last 10 s: <b class="${t.spread_cm <= 1.5 ? "ok" : "bad"}">${fmt(t.spread_cm)} cm</b> / `
        + `<b class="${t.spread_deg <= 3 ? "ok" : "bad"}">${fmt(t.spread_deg)}°</b></div>`
        + `<div>tape width <b class="${t.width_cm && Math.abs(t.width_cm - tape) <= 0.25 * tape ? "ok" : "bad"}">${fmt(t.width_cm)} cm</b>`
        + ` (your tape: ${fmt(tape)} cm)</div>`
      : "<div>No straight tape in view.</div>";
  }
}

document.addEventListener("g7:state", (e) => {
  calibState = e.detail.calib || null;
  if (dlg.open) render();
});
})();
