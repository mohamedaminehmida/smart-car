/* Simple settings card + expert switch (loaded last; uses app.js's G7: on, setParam, send, toast, cfg, snap).
   - "Settings" card for a non-expert: the driving brain (ATLAS or a classic model), Safety / Top speed / Slowest speed
     with plain captions, the camera switches, the ATLAS driving styles (presets of the group "ATLAS driving style",
     pi/presets/atlas.json), and one live line saying what the autopilot is doing and why it is slow.
   - "Expert settings" switch (remembered on this device): shows the Tuning and Test presets cards, the model details
     and the calibration tools. Off = body without the class "expert", the CSS hides every .x-expert element.
   - With ATLAS selected (body.atlas) the controls it ignores are greyed with a note (CSS .na-atlas, .atlas-note).
   - The view tabs say what each view shows for the selected brain; a classic model with the "simple" line detector
     gets a clear warning (the PID drives, the model and the gaze are NOT used).
   - Every 10 s GET /api/health: CPU temperature and the software version (a changed version = reload the page). */
(() => {
"use strict";
const G = window.G7;
if (!G) { console.error("simple.js: app.js must be loaded first"); return; }
const $ = G.$, esc = G.esc;
if (!$("simpleCard")) return;

const STYLE_GROUP = "ATLAS driving style";
const CLASSIC_DESC = {
  hybrid: "Plans ~100 steering curves ahead and drives the best; pure pursuit in sharp corners.",
  predictive: "Plans ~100 steering curves over the next 40 cm and drives the best one.",
  stanley: "Corrects the front axle's distance and angle to the line.",
  pursuit: "The previous autopilot: aims at a point on the line ahead.",
  cautious: "Slow; stops and looks when unsure (very bad lighting).",
};
const PID_WARN = "Line detector is 'simple': the plain PID steers. The model, Safety and the camera gaze are NOT used.";
const body = document.body;
let catalog = null, catalogRev = -1, fetching = false, active = [];
let lastHello = null, serverVersion = null, warnedVersion = false;
const touched = {};
const fresh = (k) => Date.now() - (touched[k] || 0) < 900;
function set(key, value) {
  touched[key] = Date.now();
  G.setParam(key, value);
}
const cfg = () => G.cfg || {};
const isAtlas = () => cfg().auto_model === "atlas";
const driving = () => !!(G.snap && G.snap.mode === "auto");

/* ------------------------------------------------------------ expert switch */
let expert = false;
try { expert = localStorage.getItem("expert") === "1"; } catch (e) {}
function setExpert(on) {
  expert = !!on;
  body.classList.toggle("expert", expert);
  $("expertToggle").checked = expert;
  try { localStorage.setItem("expert", expert ? "1" : "0"); } catch (e) {}
}
setExpert(expert);
$("expertToggle").addEventListener("change", () => {
  setExpert($("expertToggle").checked);
  G.toast(expert ? "Expert settings shown: Tuning, Test presets, model details and calibration tools."
                 : "Expert settings hidden. Everything you set there stays in effect.");
});

/* ------------------------------------------------------------ helpers */
function safetyWord(s) {
  return s >= 80 ? "very careful" : s >= 60 ? "careful" : s > 40 ? "balanced" : s > 20 ? "bold" : "very bold";
}
function mps(pct) {
  const v = +cfg().car_speed_mps;
  return v > 0 ? `≈ ${(v * pct / 100).toFixed(2)} m/s` : "";
}
function setOut(id, text) { const el = $(id); if (el.textContent !== text) el.textContent = text; }
function syncRange(el, value) { if (document.activeElement !== el && value !== undefined) el.value = value; }
// a slider keeps the keyboard otherwise (W A S D still work, but the arrows would move it): give it back
function bindRange(el, fn) {
  el.addEventListener("input", fn);
  el.addEventListener("pointerup", () => el.blur());
  el.addEventListener("change", () => el.blur());
}

/* ------------------------------------------------------------ brain */
let lastClassic = "hybrid";
try { lastClassic = localStorage.getItem("lastClassic") || lastClassic; } catch (e) {}
$("spBrain").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-brain]");
  if (!b) return;
  if (driving()) { G.toast("Stop the autopilot to change the driving brain.", "warn"); return; }
  set("auto_model", b.dataset.brain === "atlas" ? "atlas" : lastClassic);
  render();
});
$("spModel").addEventListener("change", () => {
  const v = $("spModel").value;
  lastClassic = v;
  try { localStorage.setItem("lastClassic", v); } catch (e) {}
  set("auto_model", v);
  $("spModel").blur();
  render();
});

/* ------------------------------------------------------------ knobs */
bindRange($("spSafety"), () => { set("auto_safety", 100 - +$("spSafety").value); render(); });
bindRange($("spTop"), () => {
  const v = +$("spTop").value;
  if (isAtlas()) {
    set("atlas_max_speed", v);
    if (+cfg().atlas_min_speed > v) set("atlas_min_speed", Math.max(12, v));     // keep slowest <= top
  } else set("auto_speed", v);
  render();
});
bindRange($("spMin"), () => {
  const v = +$("spMin").value;
  set("atlas_min_speed", v);
  if (+cfg().atlas_max_speed < v) set("atlas_max_speed", Math.max(15, v));
  render();
});
$("spHead").addEventListener("change", () => { set("atlas_head", $("spHead").checked); render(); });
$("spLookUp").addEventListener("change", () => { set("atlas_look_up_s", +$("spLookUp").value); $("spLookUp").blur(); render(); });
$("spGaze").addEventListener("change", () => { set("auto_gaze", $("spGaze").checked); render(); });
$("spMode").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-mode]");
  if (b) { set("drive_profile", b.dataset.mode); render(); }
});

/* ------------------------------------------------------------ driving styles (presets) */
function styles() { return catalog ? catalog.presets.filter((p) => p.group === STYLE_GROUP) : []; }
function activeStyle() { return styles().find((p) => active.some((a) => a.id === p.id)) || null; }
function modifiedKeys(p) {
  const c = cfg();
  return Object.entries(p.params).filter(([k, v]) => typeof v === "number" ? Math.abs(+c[k] - v) > 1e-6 : c[k] !== v).map(([k]) => k);
}
function matchingStyle() {        // no style applied, but the settings happen to be one of them
  return styles().find((p) => !modifiedKeys(p).length) || null;
}
let hoverId = null;
function renderStyles() {
  const list = styles(), box = $("spChips");
  if (!catalog) return;
  if (!list.length) {
    const err = (catalog.errors || []).find((e) => e.startsWith("atlas.json"));
    box.innerHTML = `<span class="sp-cap warn">${err ? "The driving styles could not be loaded: " + esc(err)
      : "No driving styles found (pi/presets/atlas.json)."}</span>`;
    $("spStyleDesc").textContent = "";
    $("spBack").hidden = true;
    return;
  }
  const act = activeStyle(), mod = act ? modifiedKeys(act) : [], same = act ? null : matchingStyle();
  const busy = driving();
  const html = list.map((p) => {
    const on = act && act.id === p.id;
    return `<button type="button" class="sp-chip${on ? " on" : ""}${on && mod.length ? " mod" : ""}${!act && same && same.id === p.id ? " same" : ""}"`
      + ` data-id="${esc(p.id)}" aria-pressed="${!!on}"${busy ? " disabled" : ""}`
      + ` title="${esc(p.description + (busy ? "\n\nStop the autopilot to change the style." : ""))}">${esc(p.name)}</button>`;
  }).join("");
  if (box.dataset.html !== html) { box.innerHTML = html; box.dataset.html = html; }
  const shown = list.find((p) => p.id === hoverId) || act || same;
  let desc = shown ? shown.description : "Pick a style: one click sets Safety, Top speed, Slowest speed and the camera.";
  if (act && mod.length && shown === act) desc = `${act.name}, changed by you (${mod.length} setting${mod.length > 1 ? "s" : ""}). ` + desc;
  else if (!act && same && shown === same) desc = `Your settings are the same as '${same.name}'. ` + desc;
  setOut("spStyleDesc", desc);
  $("spBack").hidden = !act;
  $("spBack").disabled = false;
}
$("spChips").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-id]");
  if (!b) return;
  if (driving()) { G.toast("Stop the autopilot first: each recorded run is tagged with the style it started with.", "warn"); return; }
  const act = activeStyle();
  if (act && act.id === b.dataset.id && !modifiedKeys(act).length) return;   // already on
  G.send({ t: "preset_apply", id: b.dataset.id });
});
$("spChips").addEventListener("pointerover", (e) => {
  const b = e.target.closest("button[data-id]");
  hoverId = b ? b.dataset.id : null;
  renderStyles();
});
$("spChips").addEventListener("pointerleave", () => { hoverId = null; renderStyles(); });
$("spBack").addEventListener("click", () => {
  const act = activeStyle();
  // removing the style puts back exactly the values you had before it; while driving only "restore all" is allowed
  if (act && !driving()) G.send({ t: "preset_remove", id: act.id });
  else G.send({ t: "preset_restore" });
});

async function fetchCatalog() {
  if (fetching) return;
  fetching = true;
  try {
    const r = await fetch("/api/presets", { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    catalog = await r.json();
    catalogRev = catalog.rev;
  } catch (e) {
    console.warn("simple: presets not loaded", e);
    if (!catalog) $("spChips").innerHTML = '<span class="sp-cap warn">The driving styles could not be loaded (retrying).</span>';
  } finally {
    fetching = false;
  }
  renderStyles();
}

/* ------------------------------------------------------------ render the card from the config */
function render() {
  const c = cfg();
  if (c.auto_model === undefined) return;
  const atlas = isAtlas();
  body.classList.toggle("atlas", atlas);
  $("simpleCard").classList.toggle("is-atlas", atlas);
  for (const b of $("spBrain").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String((b.dataset.brain === "atlas") === atlas));
    b.classList.toggle("locked", driving());
    b.title = driving() ? "Stop the autopilot to change the driving brain." : "";
  }
  $("spClassic").hidden = atlas;
  // classic models: the list from the car (autopilot.models), without ATLAS
  const ap = (G.snap && G.snap.autopilot) || {};
  const models = (ap.models || Object.keys(CLASSIC_DESC)).filter((m) => m !== "atlas");
  const sel = $("spModel");
  if (sel.dataset.list !== models.join()) {
    sel.innerHTML = models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    sel.dataset.list = models.join();
  }
  if (!atlas) {
    if (document.activeElement !== sel && !fresh("auto_model")) sel.value = c.auto_model;
    lastClassic = c.auto_model;
    setOut("spModelDesc", CLASSIC_DESC[c.auto_model] || "");
  }
  const pid = !atlas && c.vision_mode === "simple";
  for (const id of ["spPidWarn", "apPidWarn"]) {
    const w = $(id);
    w.hidden = !pid;
    if (pid && !w.dataset.on) {
      w.innerHTML = `${esc(PID_WARN)} <button type="button" class="sp-link">Use the tape detector</button>`;
      w.querySelector("button").onclick = () => { set("vision_mode", "tape"); render(); };
    }
    w.dataset.on = pid ? "1" : "";
  }
  // Safety (the slider runs careful -> bold: value = 100 - safety)
  if (!fresh("auto_safety")) syncRange($("spSafety"), 100 - c.auto_safety);
  const safety = fresh("auto_safety") ? 100 - +$("spSafety").value : c.auto_safety;
  setOut("spSafetyOut", `${safety} · ${safetyWord(safety)}`);
  $("spSafety").disabled = pid;
  // Top speed: ATLAS's own, or the classic cruise
  const top = $("spTop");
  const [lo, hi, key] = atlas ? [15, 100, "atlas_max_speed"] : [10, 100, "auto_speed"];
  if (+top.min !== lo) top.min = lo;
  if (+top.max !== hi) top.max = hi;
  if (!fresh(key)) syncRange(top, c[key]);
  const topV = fresh(key) ? +top.value : c[key];
  setOut("spTopLbl", atlas ? "Top speed" : "Cruise speed");
  setOut("spTopOut", `${topV}%` + (mps(topV) ? `  ${mps(topV)}` : ""));
  const measured = Math.abs(+c.car_speed_mps - 0.5) > 1e-6;
  setOut("spTopCap", (atlas ? "The fastest it may go on a straight it knows well; bends and doubt slow it down."
    : "The classic models' cruise speed; the speed mode and Safety scale it.")
    + (c.car_speed_mps !== undefined && !measured ? " (m/s from the default 0.50 m/s at 100 %: not measured on this car.)" : ""));
  if (!fresh("atlas_min_speed")) syncRange($("spMin"), c.atlas_min_speed);
  const minV = fresh("atlas_min_speed") ? +$("spMin").value : c.atlas_min_speed;
  setOut("spMinOut", `${minV}%` + (mps(minV) ? `  ${mps(minV)}` : ""));
  // switches
  if (document.activeElement !== $("spHead")) $("spHead").checked = !!c.atlas_head;
  const lu = $("spLookUp"), luv = +c.atlas_look_up_s;
  if (![...lu.options].some((o) => +o.value === luv)) {       // a value set in Tuning: show it too
    lu.querySelectorAll("option[data-custom]").forEach((o) => o.remove());
    lu.insertAdjacentHTML("beforeend", `<option value="${luv}" data-custom="1">every ${luv} s</option>`);
  }
  if (document.activeElement !== lu) lu.value = String(luv);
  lu.disabled = !c.atlas_head;
  lu.title = c.atlas_head ? "ATLAS raises the camera now and then (when it knows the line ahead well enough)."
    : "Needs 'ATLAS moves the camera'.";
  if (document.activeElement !== $("spGaze")) $("spGaze").checked = !!c.auto_gaze;
  $("spGaze").disabled = pid;
  for (const b of $("spMode").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.mode === c.drive_profile));
  renderStyles();
  renderTabs(atlas);
}

/* ------------------------------------------------------------ view tabs: what each view shows */
const TABS = {
  atlas: { raw: ["Camera", "The camera picture as it is"],
           overlay: ["Tracking", "The camera picture with what ATLAS found and the path it drives"],
           mask: ["Tape likeness", "mask = ATLAS's tape likeness: how much each pixel looks like the tape (bright = tape)"],
           pipeline: ["Floor map", "pipeline = ATLAS floor map: its memory of the floor seen from above (bright = tape, green = the line it follows, red = predicted)"] },
  classic: { raw: ["Camera", "The camera picture as it is"], overlay: ["Tracking", "The camera picture with the line found"],
             mask: ["Mask", "What the line detector counts as tape"], pipeline: ["Pipeline", "Every step of the line detector, side by side"] },
};
let tabsFor = null;
function renderTabs(atlas) {
  const k = atlas ? "atlas" : "classic";
  if (tabsFor === k) return;
  tabsFor = k;
  for (const b of document.querySelectorAll("#viewTabs button")) {
    const t = TABS[k][b.dataset.view];
    if (!t) continue;
    const span = b.querySelector(".vt");
    if (span) span.textContent = t[0];
    b.title = t[1];
  }
}

/* ------------------------------------------------------------ what the autopilot is doing */
const LIMIT = {
  "top speed": "at your top speed", "cruise": "at cruise speed", "bend ahead": "slowing for a bend ahead",
  "short view of the line": "slow: it sees only a short piece of line ahead",
  "end of the line ahead": "slowing: the line ends ahead", "unsure of the line": "slow: unsure of the line",
  "off the line": "slow: off the line, steering back", "camera looking up": "slow: the camera is looking up",
  "obstacle": "slow: obstacle ahead",
};
function doing(m) {
  const tr = m.track || {}, p = m.plan || {}, atlas = isAtlas();
  if (m.estop) return ["bad", "Emergency stop. Press Re-arm (R) when it is safe."];
  if (!m.link && m.mode === "auto") return ["bad", "No link with this console."];
  if (m.mode !== "auto") {
    if (m.maneuver && m.maneuver.active) return ["", "A manoeuvre is running."];
    if (m.line_ready) return ["ok", "Ready: the line is under the car. Press AUTOPILOT (P) to go."];
    return ["", atlas ? "Autopilot off. Put the car near the tape: ATLAS looks for the line itself when you press AUTOPILOT."
                      : "Autopilot off. Put the car on the tape, then press AUTOPILOT (P)."];
  }
  if (m.auto_state === "blocked") return ["warn", `Waiting: obstacle${m.obstacle && m.obstacle.cm != null ? " " + m.obstacle.cm + " cm" : ""} ahead.`];
  const parts = [];
  let level = "ok";
  const lim = String(p.limit || "");
  if (lim) {
    const stop = lim.includes("(stop and look)");
    const base = lim.replace(" (stop and look)", "");
    let t = LIMIT[base] || base;
    if (base === "short view of the line" && p.known_cm != null) t = `slow: it knows only ${p.known_cm} cm of line ahead`;
    if (base === "unsure of the line" && p.conf != null) t = `slow: unsure of the line (${Math.round(p.conf * 100)} % sure)`;
    if (base === "off the line" && p.off_cm != null) t = `slow: ${Math.abs(p.off_cm).toFixed(0)} cm off the line, steering back`;
    if (stop) { t = `stopped to look (${t.replace(/^slow: /, "")})`; level = "warn"; }
    else if (base !== "top speed" && base !== "cruise") level = /lost|unknown|looking for/.test(base) ? "bad" : "warn";
    parts.push(t[0].toUpperCase() + t.slice(1));
  } else if (m.auto_state === "search" || m.auto_state === "lost") {
    parts.push("Looking for the line"); level = "warn";
  } else parts.push("Following the line");
  if (typeof p.v === "number" && p.v > 0.005) parts.push(`${p.v.toFixed(2)} m/s`);
  if (atlas && p.model === "atlas") {
    if (p.known_cm != null && !/known|short view/.test(parts[0])) parts.push(`knows ${p.known_cm} cm ahead`);
    if (p.head) parts.push(`camera: ${p.head}`);
  } else if (tr.found && typeof tr.conf === "number") parts.push(`line ${Math.round(tr.conf * 100)} % sure`);
  const vh = m.vision || {};
  const fps = typeof vh.fps === "number" ? vh.fps : m.fps, lat = typeof vh.lat_ms === "number" ? vh.lat_ms : m.latency;
  if ((typeof fps === "number" && fps < 8) || (typeof lat === "number" && lat > 150)) {
    parts.push(`vision slow (${Math.round(fps)} fps, ${Math.round(lat)} ms): it reacts late`);
    if (level === "ok") level = "warn";
  }
  return [level, parts.join(" · ")];
}

/* ------------------------------------------------------------ messages from the car */
let shownActive = "", lastAuto = null;
G.on("hello", (m) => {
  lastHello = m;
  if (m.presets && Array.isArray(m.presets.presets)) { catalog = m.presets; catalogRev = catalog.rev; }
  else fetchCatalog();
  const v = m.server && m.server.version;
  if (v) {
    if (serverVersion && v !== serverVersion && !warnedVersion) {
      warnedVersion = true;
      $("spUpdate").hidden = false;
    }
    serverVersion = serverVersion || v;
  }
  render();
});
G.on("cfg", () => render());
G.on("state", (m) => {
  $("spOffline").hidden = true;
  $("simpleCard").classList.remove("offline");
  const pv = m.presets;
  if (pv) {
    if (pv.rev !== catalogRev) fetchCatalog();
    const a = (pv.active && pv.active.presets) || [];
    const key = JSON.stringify(a.map((x) => x.id));
    if (key !== shownActive) { shownActive = key; active = a; renderStyles(); }
  }
  const auto = m.mode === "auto";
  if (auto !== lastAuto) { lastAuto = auto; render(); }
  const [level, text] = doing(m);
  const d = $("spDoing");
  if (d.dataset.level !== level) d.dataset.level = level;
  setOut("spDoingTxt", text);
});
// offline: grey the card (the socket watchdog in app.js reconnects)
setInterval(() => {
  const off = body.classList.contains("offline");
  $("spOffline").hidden = !off;
  $("simpleCard").classList.toggle("offline", off);
}, 1000);

/* ------------------------------------------------------------ health: CPU temperature, version */
async function health() {
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    if (!r.ok) return;
    const h = await r.json();
    G.health = h;
    if (h.version && serverVersion && h.version !== serverVersion && !warnedVersion) {
      warnedVersion = true;
      $("spUpdate").hidden = false;
    }
    if (h.version && !serverVersion) serverVersion = h.version;
  } catch (e) { /* offline: the link pill says so */ }
}
$("simpleCard").insertAdjacentHTML("afterbegin",
  '<p class="sp-update" id="spUpdate" hidden>The car\'s software was updated. <button type="button" class="sp-link" id="spReload">Reload the page</button></p>');
$("spReload").onclick = () => location.reload();
health();
setInterval(health, 10000);
})();
