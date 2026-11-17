/* Autopilot extras for the console (loaded after app.js; uses its globals send, $, setParam, onStateHooks).
   Sections: [C1] autopilot model / safety knob, [C2] gaze (active camera). */

// ===== [C1] autopilot model / safety knob =====
// - "Following model" (Param auto_model) and "Safety / speed" (Param auto_safety, 0..100 %) in the Drive card.
//   The slider runs from Safe (left, 100 % safety) to Fast (right, 0 %), like the speed sliders above it.
// - Shows the cruise speed the knob gives (auto_speed x the safety factor, computed by the car), the active model and
//   safety in the autopilot button's sub-label, and draws the line the model PREDICTS beyond what the camera saw
//   (orange dashes) on the Path planner card.
// - The car sends {autopilot: {model, active, models, safety, cruise, v, conf}} in every state message
//   (core.snapshot), so these controls do not depend on the config handshake. Settings go out with setParam.
// Runs as a G7.on("state") hook: AFTER app.js has written the sub-label and drawn the plan.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  if (!$("apCtrl")) return;
  const touched = {};                       // a control the user just changed: the car's echo may lag behind
  const set = (key, value) => {
    touched[key] = Date.now();
    if (window.setParam) window.setParam(key, value);
    else if (window.send) window.send({ t: "set", key, value });
  };
  const fresh = (k) => Date.now() - (touched[k] || 0) < 800;
  const DESC = {
    hybrid: "Plans ~100 steering curves ahead and drives the best; pure pursuit takes over in sharp corners.",
    predictive: "Plans ~100 steering curves over the next 40 cm and drives the best one.",
    stanley: "Corrects the front axle's distance and angle to the line.",
    pursuit: "The previous autopilot: aims at a point on the line ahead.",
    cautious: "Slow; stops and looks when unsure (very bad lighting).",
  };
  const css = document.createElement("style");      // small, scoped styles (the global look belongs to style.css)
  css.textContent = `
.ap-ctrl { margin: 2px 0 10px; }
.ap-model { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
.ap-model select { background: #0d1526; color: var(--text); border: 1px solid var(--line); border-radius: 8px; padding: 4px 8px; }
.ap-desc { margin: 4px 0 8px; font-size: 11px; color: var(--muted); min-height: 1.2em; }
.ap-safety { margin-bottom: 2px; }
.ap-scale { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: -4px; }
.ap-scale #apCruise { color: var(--cyan); font-family: var(--mono, monospace); }`;
  document.head.appendChild(css);

  const sel = $("apModel"), slider = $("sSafety"), out = $("oSafety");
  sel.addEventListener("change", () => { set("auto_model", sel.value); $("apDesc").textContent = DESC[sel.value] || ""; });
  slider.addEventListener("input", () => {
    const safety = 100 - +slider.value;
    out.textContent = `${safety}% safe`;
    set("auto_safety", safety);
  });

  function sync(ap) {
    if (!ap || ap.safety === undefined) return;
    if (ap.models && sel.options.length !== ap.models.length) {
      sel.innerHTML = ap.models.map((m) => `<option value="${m}">${m}</option>`).join("");
    }
    if (document.activeElement !== sel && !fresh("auto_model")) sel.value = ap.model;
    $("apDesc").textContent = DESC[sel.value] || "";
    if (document.activeElement !== slider && !fresh("auto_safety")) {
      slider.value = 100 - ap.safety;
      out.textContent = `${ap.safety}% safe`;
    }
    $("apCruise").textContent = `cruise ${ap.cruise}% (${(+ap.v).toFixed(2)} m/s)`;
  }

  // the predicted continuation of the line on the Path planner canvas (same scale as app.js's drawPlan)
  const PLAN_FWD = 0.8, PLAN_SIDE = 0.45;
  function drawPredicted(p) {
    const cv = $("planCanvas");
    if (!cv || !p || !p.predicted || !p.predicted.length || !p.path || !p.path.length) return;
    const ctx = cv.getContext("2d");
    const w = cv.clientWidth, h = cv.clientHeight;
    const sc = Math.min(h / (PLAN_FWD + 0.08), w / (2 * PLAN_SIDE));
    const X = (x) => w / 2 + x * sc, Y = (z) => h - 14 - z * sc;
    const pts = [p.path[p.path.length - 1], ...p.predicted];
    ctx.save();
    ctx.setLineDash([5, 5]); ctx.strokeStyle = "#ffb347"; ctx.lineWidth = 2;
    ctx.beginPath(); pts.forEach(([x, z], i) => (i ? ctx.lineTo(X(x), Y(z)) : ctx.moveTo(X(x), Y(z)))); ctx.stroke();
    ctx.fillStyle = "#ffb347"; ctx.font = "11px ui-monospace, monospace";
    const [lx, lz] = pts[pts.length - 1];
    ctx.fillText("predicted", Math.min(X(lx) + 4, w - 64), Math.max(Y(lz), 12));
    ctx.restore();
  }

  function onState(m) {
    const ap = m.autopilot;
    sync(ap);
    if (ap && ap.model) {           // app.js has just written the sub-label: add the model and the safety to it
      const name = m.mode === "auto" ? ap.active : ap.model;    // (the choice applies when the autopilot runs)
      const sub = $("autoSub");
      if (sub && !sub.textContent.includes(" · " + name)) sub.textContent += ` · ${name} ${ap.safety}%`;
    }
    drawPredicted(m.plan);
  }
  if (window.G7 && window.G7.on) window.G7.on("state", onState);
  else window.addEventListener("car:state", (e) => onState(e.detail));
})();
// ===== [C1] end =====

// ===== [C2] gaze =====
// The "Autopilot moves the camera" toggle in the camera card, and what the gaze controller is doing right now.
(() => {
  "use strict";
  const box = document.getElementById("gazeToggle");
  if (!box) return;
  const chip = document.getElementById("gazeState"), info = document.getElementById("gazeInfo");
  box.addEventListener("change", () => {
    if (window.setParam) window.setParam("auto_gaze", box.checked);
    else if (window.send) window.send({ t: "set", key: "auto_gaze", value: box.checked });
  });
  const LEVEL = { "close-up (glare)": "warn", "slow (glare)": "warn", scan: "warn", paused: "", checking: "",
                  "look-into-bend": "ok", follow: "ok", "head fixed": "bad", off: "" };
  (window.onStateHooks = window.onStateHooks || []).push((m) => {
    const g = m.gaze;
    if (!g) return;
    if (document.activeElement !== box) box.checked = !!g.on;
    const state = !g.on ? "off" : g.state;
    chip.textContent = state === "look-into-bend" ? `looking ${g.yaw > 0 ? "right" : "left"} ${Math.abs(g.yaw).toFixed(0)}°`
      : state === "paused" ? `paused ${g.paused_s.toFixed(0)} s (manual camera)` : state;
    chip.className = "chip " + (LEVEL[state] || "");
    chip.title = g.on && !g.pose_aware
      ? "The head stays still until the perception measures each frame with the head angles (pose-aware geometry)."
      : "What the autopilot does with the camera head.";
    // image quality is shown even in manual mode: drive over the floor and watch it to set the thresholds
    let text = `clutter ${g.clutter.toFixed(2)} · glare ${(g.glare * 100).toFixed(0)}%`;
    if (g.on && g.speed < 0.99) text += ` · speed x${g.speed.toFixed(2)}`;
    info.textContent = text;
  });
})();
// ===== [C2] end =====
