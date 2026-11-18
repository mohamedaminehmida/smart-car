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

// ===== [T] speed mode + smart tracking state =====
// - Guide / Normal / Race buttons (Param drive_profile), the effective top speed the car computes from the mode, the
//   knob and the override (state.autopilot: mode, v, cruise, override, guide_v), an override field in m/s
//   (Param speed_override_mps, 0 = off) and "Recommended" (guide pace back to 0.35 m/s, override off).
// - One status line from state.tracking (core.snapshot): what limits the speed right now (blurred picture, two
//   possible lines, sharp corner, rejoining), the lost-line recovery phase, the hypotheses being weighed and where the
//   tracking asks the head to look.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const box = $("tkCtrl");
  if (!box) return;
  const RECOMMENDED = 0.35;
  const touched = {};
  const set = (key, value) => {
    touched[key] = Date.now();
    if (window.setParam) window.setParam(key, value);
    else if (window.send) window.send({ t: "set", key, value });
  };
  const fresh = (k) => Date.now() - (touched[k] || 0) < 800;
  const css = document.createElement("style");
  css.textContent = `
.tk-ctrl { margin-top: 8px; }
.tk-modes { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.tk-modes button, .tk-row button { background: #0d1526; color: var(--muted); border: 1px solid var(--line); border-radius: 8px; padding: 5px 6px; font-size: 12px; cursor: pointer; }
.tk-modes button[aria-pressed="true"] { color: var(--text); border-color: var(--cyan); box-shadow: inset 0 0 0 1px var(--cyan); }
.tk-modes button[data-mode="race"][aria-pressed="true"] { border-color: var(--magenta, #ff4fd8); box-shadow: inset 0 0 0 1px var(--magenta, #ff4fd8); }
.tk-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-top: 6px; font-size: 11px; color: var(--muted); }
.tk-row #tkTop { color: var(--cyan); font-family: var(--mono, monospace); }
.tk-row input { width: 4.6em; background: #0d1526; color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 2px 4px; }
.tk-state { margin: 6px 0 0; font-size: 11px; min-height: 1.2em; color: var(--muted); }
.tk-state.warn { color: #ffb347; } .tk-state.bad { color: #ff4d5e; }`;
  document.head.appendChild(css);

  const buttons = [...box.querySelectorAll(".tk-modes button")];
  const over = $("tkOverride");
  buttons.forEach((b) => b.addEventListener("click", () => {
    set("drive_profile", b.dataset.mode);
    buttons.forEach((o) => o.setAttribute("aria-pressed", o === b ? "true" : "false"));
  }));
  over.addEventListener("change", () => set("speed_override_mps", Math.max(0, +over.value || 0)));
  $("tkRecommended").addEventListener("click", () => {
    set("speed_override_mps", 0); set("guide_speed_mps", RECOMMENDED); set("drive_profile", "guide"); over.value = "";
    buttons.forEach((o) => o.setAttribute("aria-pressed", o.dataset.mode === "guide" ? "true" : "false"));
  });

  const PHASE = { brake: "stopping", look: "looking where the line went", beep: "about to reverse (beep)",
                  reverse: "reversing a few cm", look2: "looking again", arc: "creeping on an arc towards it", scan: "scanning left and right",
                  alert: "line not found - waiting, put the car back on the line", rejoin: "line found - rejoining" };
  function onState(m) {
    const ap = m.autopilot || {}, tk = m.tracking || (m.plan && m.plan.track) || null;
    if (ap.mode && !fresh("drive_profile")) {
      buttons.forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === ap.mode ? "true" : "false"));
    }
    if (ap.v !== undefined) {
      const why = ap.override ? "your override" : ap.mode === "guide" ? "walking pace" : ap.mode === "race" ? "race" : "cruise";
      $("tkTop").textContent = `top speed ${(+ap.v).toFixed(2)} m/s (${ap.cruise}%, ${why})`;
    }
    if (document.activeElement !== over && !fresh("speed_override_mps") && ap.override_v !== undefined) {
      over.value = ap.override_v > 0 ? ap.override_v : "";
    }
    const el = $("tkState");
    let text = "", level = "";
    if (tk && m.mode === "auto") {
      const rec = tk.recovery, hyp = tk.hyp || {};
      if (rec) {
        text = `Lost line: ${PHASE[rec.phase] || rec.phase}` + (rec.side ? ` (${rec.side > 0 ? "right" : "left"})` : "")
          + (rec.reversed_cm ? `, reversed ${rec.reversed_cm} cm` : "");
        level = rec.phase === "alert" ? "bad" : "warn";
      } else if (tk.corner) {
        text = `Sharp corner ${tk.corner.side > 0 ? "right" : "left"}: ${tk.corner.phase === "turn" ? "full lock" : "creeping, looking into the exit"}`;
        level = "warn";
      } else if (hyp.ambiguity > 0.05) {
        text = `Two possible lines (${Math.round(hyp.ambiguity * 100)}% undecided): slowing down and looking`;
        level = "warn";
      } else if (tk.cap) {
        text = `Speed limited: ${tk.cap[1]} (${(+tk.cap[0]).toFixed(2)} m/s)`;
      } else if (hyp.used && hyp.used !== "chosen") {
        text = `Route memory: following the detector's ${hyp.used}`;
      }
      if (tk.head && !rec) text += (text ? " · " : "") + `head ${tk.head.yaw > 0 ? "right" : "left"} ${Math.abs(tk.head.yaw).toFixed(0)}°`;
    }
    el.textContent = text;
    el.className = "tk-state " + level;
  }
  if (window.G7 && window.G7.on) window.G7.on("state", onState);
  else window.addEventListener("car:state", (e) => onState(e.detail));
})();
// ===== [T] end =====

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
