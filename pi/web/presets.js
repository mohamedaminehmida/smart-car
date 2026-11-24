/* Test presets card [U]: one button per ready-made set of settings (pi/presets/*.json, car/presets.py), what the
   active presets changed, "Back to my settings", test plans (several presets, one autopilot run each) and the
   team's own presets. Uses the globals of app.js (G7.on, send, esc, toast, params). */
(() => {
"use strict";
const G = window.G7;
if (!G) { console.error("presets.js: app.js must be loaded first"); return; }
const $ = G.$, esc = G.esc;
const root = $("presetRoot");
if (!root) return;

const END = { end_of_line: "end of line", line_lost: "line lost", user: "stopped by you", estop: "emergency stop",
              link_lost: "connection lost", other: "switched off" };
let catalog = { rev: -1, presets: [], groups: [], errors: [] };
let view = { active: null, plan: null, rev: -1 };
let tab = null, picking = false, pick = [], repeat = 1, saving = false, fetching = false;
let shownActive = "", shownPlan = "", shownBusy = null;
try { tab = localStorage.getItem("presetTab"); } catch (e) {}

/* ------------------------------------------------------------ skeleton (built once) */
root.innerHTML = `
  <div class="pr-active" id="prActive" hidden></div>
  <div class="pr-plan" id="prPlan" hidden></div>
  <div class="pr-tabs" id="prTabs" role="tablist" aria-label="Preset groups"></div>
  <p class="pr-about" id="prAbout"></p>
  <div class="pr-grid" id="prGrid"></div>
  <div class="pr-tools">
    <button type="button" class="mini" id="prPlanBtn" title="Pick several presets: the console then applies them one after the other, one autopilot run each, and notes how each run went">Test plan&hellip;</button>
    <button type="button" class="mini" id="prSaveBtn" title="Store every test setting as it is now as one of your presets (calibration and wiring are left out)">Save current settings</button>
    <button type="button" class="mini" id="prReload" title="Read the preset files again (after editing pi/presets/*.json on the car)">Reload</button>
  </div>
  <form class="pr-save" id="prSave" hidden>
    <label>Name<input id="prSaveName" maxlength="40" required placeholder="e.g. Track B, slow and calm"></label>
    <label>What it is for (optional)<input id="prSaveDesc" maxlength="300" placeholder="what it tests, what to look for"></label>
    <div class="pr-row"><button type="submit" class="mini primary">Save preset</button><button type="button" class="mini" id="prSaveCancel">Cancel</button></div>
  </form>
  <details class="pr-errors" id="prErrors" hidden><summary></summary><ul></ul></details>`;

/* ------------------------------------------------------------ helpers */
function paramOf(key) { return (G.params || []).find((p) => p.key === key); }
function fmtVal(key, v) {
  if (v === null || v === undefined) return "--";
  if (typeof v === "boolean") return v ? "on" : "off";
  const p = paramOf(key);
  if (typeof v === "number" && p && p.kind === "float") return String(+v.toFixed(4));
  return String(v);
}
function labelOf(key) { const p = paramOf(key); return p ? p.label : key; }
function byId(id) { return catalog.presets.find((p) => p.id === id); }
function activeIds() { return new Set(((view.active && view.active.presets) || []).map((p) => p.id)); }
function auto() { return !!(G.snap && G.snap.mode === "auto"); }
function planRunning() { return !!(view.plan && view.plan.state === "running"); }
function busyReason() {
  if (planRunning()) return "A test plan is running: it chooses the presets (stop it to pick by hand).";
  if (auto()) return "Stop the autopilot first: each run is tagged with the presets it started with.";
  return "";
}

/* ------------------------------------------------------------ groups and buttons */
function renderTabs() {
  const groups = catalog.groups.filter((g) => g.name === "My presets" || catalog.presets.some((p) => p.group === g.name));
  if (!groups.some((g) => g.name === tab)) tab = groups.length ? groups[0].name : null;
  const act = activeIds();
  $("prTabs").innerHTML = groups.map((g) => {
    const on = catalog.presets.some((p) => p.group === g.name && act.has(p.id));
    return `<button type="button" role="tab" aria-selected="${g.name === tab}" data-tab="${esc(g.name)}"${on ? ' class="has-active"' : ""}>${esc(g.name)}</button>`;
  }).join("");
  const g = groups.find((x) => x.name === tab);
  $("prAbout").textContent = g ? g.about : "";
}

function renderGrid() {
  const act = activeIds(), busy = busyReason();
  const list = catalog.presets.filter((p) => p.group === tab);
  if (!list.length) {
    $("prGrid").innerHTML = `<p class="hint">${tab === "My presets"
      ? "No presets of your own yet: set the car up as you like, then press <b>Save current settings</b>."
      : "No presets in this group."}</p>`;
    return;
  }
  $("prGrid").innerHTML = list.map((p) => {
    const on = act.has(p.id);
    const n = pick.indexOf(p.id);
    const cls = ["pr-btn", on ? "on" : "", picking && n >= 0 ? "picked" : "", !picking && busy ? "busy" : ""].join(" ").trim();
    const tip = `${p.description}\n\nSets: ${Object.entries(p.params).slice(0, 14).map(([k, v]) => `${k} = ${fmtVal(k, v)}`).join(", ")}`
      + (Object.keys(p.params).length > 14 ? ", ..." : "") + (!picking && busy ? `\n\n${busy}` : "");
    return `<div class="pr-item">
      <button type="button" class="${cls}" data-id="${esc(p.id)}" aria-pressed="${on}" title="${esc(tip)}">
        <b>${esc(p.name)}</b><small>${esc(p.description)}</small>
        ${picking && n >= 0 ? `<i class="pr-num">${n + 1}</i>` : on ? '<i class="pr-on">active</i>' : ""}
      </button>
      ${p.user && !picking ? `<button type="button" class="pr-del" data-del="${esc(p.id)}" title="Delete the preset '${esc(p.name)}'" aria-label="Delete ${esc(p.name)}">&times;</button>` : ""}
    </div>`;
  }).join("");
}

function renderErrors() {
  const box = $("prErrors"), errs = catalog.errors || [];
  box.hidden = !errs.length;
  box.querySelector("summary").textContent = `${errs.length} preset${errs.length > 1 ? "s" : ""} skipped (invalid)`;
  box.querySelector("ul").innerHTML = errs.map((e) => `<li>${esc(e)}</li>`).join("");
}

function renderAll() { renderTabs(); renderGrid(); renderErrors(); renderPick(); }

/* ------------------------------------------------------------ what is active */
function renderActive() {
  const a = view.active, box = $("prActive"), tag = $("prTag");
  tag.textContent = a ? a.name : "my settings";
  tag.title = a ? `Active presets: ${a.name}` : "No preset: your own settings";
  tag.dataset.state = a ? (planRunning() ? "plan" : "on") : "";
  box.hidden = !a;
  if (!a) { box.innerHTML = ""; return; }
  const items = a.presets || [];
  const rows = [];
  for (const it of items) {
    for (const [k, [mine, now]] of Object.entries(it.changed || {})) {
      rows.push(`<li title="${esc(k)}"><span class="pr-key">${esc(labelOf(k))}</span>`
        + `<span class="pr-val mono"><s>${esc(fmtVal(k, mine))}</s> &rarr; <b>${esc(fmtVal(k, now))}</b></span></li>`);
    }
  }
  const same = items.reduce((n, it) => n + (it.same || []).length, 0);
  const over = items.reduce((n, it) => n + (it.overridden || []).length, 0);
  const notes = [same ? `${same} already had the preset's value` : "", over ? `${over} set by a later preset` : ""].filter(Boolean).join(", ");
  box.innerHTML = `
    <div class="pr-chips">${items.map((it) => `<span class="pr-chip" title="${esc(it.group)}">
      <small>${esc(it.group)}</small> ${esc(it.name)}
      ${planRunning() ? "" : `<button type="button" data-rm="${esc(it.id)}" title="Remove this preset (its settings go back to yours)" aria-label="Remove ${esc(it.name)}">&times;</button>`}</span>`).join("")}</div>
    <details class="pr-changes"${rows.length <= 4 ? " open" : ""}><summary>${rows.length} setting${rows.length === 1 ? "" : "s"} changed${notes ? ` <small>(${esc(notes)})</small>` : ""}</summary>
      <ul>${rows.join("") || "<li><span class=\"pr-key\">Nothing: your settings already had these values.</span></li>"}</ul></details>
    <button type="button" class="wide-btn pr-restore" id="prRestore" title="Put back every setting a preset changed, exactly as you had it">&#8634; Back to my settings</button>`;
}

/* ------------------------------------------------------------ test plan */
function stepText(s, i, plan) {
  const r = s.result || {};
  if (s.state === "ready") return "applied: put the car on the line and start the autopilot (P)";
  if (s.state === "running") return "running&hellip;";
  if (s.state === "skipped") return "skipped";
  if (s.state === "done") {
    const parts = [];
    if (r.duration_s !== undefined) parts.push(`${Math.round(r.duration_s)} s`);
    if (r.end_reason) parts.push(END[r.end_reason] || r.end_reason);
    if (r.mean_speed_pct !== undefined && r.mean_speed_pct !== null) parts.push(`mean ${r.mean_speed_pct} %`);
    if (r.max_abs_offset_cm !== undefined && r.max_abs_offset_cm !== null) parts.push(`max off ${r.max_abs_offset_cm} cm`);
    if (r.time_searching_s) parts.push(`searching ${r.time_searching_s} s`);
    return esc(parts.join(", "));
  }
  return plan.state === "running" ? "" : "not run";
}
function renderPlan() {
  const box = $("prPlan"), plan = view.plan;
  if (picking) { renderPick(); return; }
  box.hidden = !plan;
  if (!plan) { box.innerHTML = ""; return; }
  const n = plan.steps.length, done = plan.steps.filter((s) => s.state === "done").length;
  const head = plan.state === "running" ? `Test plan: run ${Math.min(plan.i + 1, n)} of ${n}`
    : plan.state === "done" ? `Test plan finished: ${done} of ${n} runs` : `Test plan stopped: ${done} of ${n} runs`;
  box.innerHTML = `
    <div class="pr-plan-head"><b>${esc(head)}</b></div>
    <ol class="pr-steps">${plan.steps.map((s, i) => `<li class="st-${esc(s.state)}${plan.state === "running" && i === plan.i ? " cur" : ""}">
      <span class="pr-step-name">${esc(s.name)}</span><span class="pr-step-txt">${stepText(s, i, plan)}</span></li>`).join("")}</ol>
    ${plan.state === "running" ? `<p class="hint">Each run is recorded with its preset; after it ends (any reason) the next preset is applied. A run you stop within 3 s is not counted.</p>` : `<p class="hint">Compare the runs: Sessions card &gt; Download, then <code>python pi/tools/session_report.py runs.zip</code> (table "By test preset").</p>`}
    <div class="pr-row">${plan.state === "running"
      ? `<button type="button" class="mini" id="prPlanSkip" title="Skip this preset and apply the next one">Skip this one</button><button type="button" class="mini danger" id="prPlanStop" title="Stop the plan: settings go back to what they were before it">Stop plan</button>`
      : `<button type="button" class="mini" id="prPlanClose">Close</button>`}</div>`;
}
function renderPick() {
  const box = $("prPlan");
  $("prPlanBtn").setAttribute("aria-pressed", String(picking));
  if (!picking) return;
  box.hidden = false;
  const total = pick.length * repeat;
  box.innerHTML = `
    <div class="pr-plan-head"><b>New test plan</b><small>tap presets in the order to run them (any group)</small></div>
    <div class="pr-chips">${pick.length ? pick.map((id, i) => { const p = byId(id); return `<span class="pr-chip"><small>${i + 1}</small> ${esc(p ? p.name : id)}
      <button type="button" data-unpick="${i}" aria-label="Remove from the plan">&times;</button></span>`; }).join("")
      : '<span class="hint">Nothing picked yet. Tip: start with the group\'s Default as the reference.</span>'}</div>
    <div class="pr-row">
      <label class="pr-rep">Each <select id="prRepeat">${[1, 2, 3].map((k) => `<option value="${k}"${k === repeat ? " selected" : ""}>${k}x</option>`).join("")}</select></label>
      <button type="button" class="mini primary" id="prPlanGo"${pick.length ? "" : " disabled"}>Start plan (${total} run${total === 1 ? "" : "s"})</button>
      <button type="button" class="mini" id="prPickCancel">Cancel</button>
    </div>`;
}

/* ------------------------------------------------------------ actions */
root.addEventListener("click", (e) => {
  const t = e.target.closest("button");
  if (!t || !root.contains(t)) return;
  if (t.dataset.tab !== undefined) {
    tab = t.dataset.tab;
    try { localStorage.setItem("presetTab", tab); } catch (err) {}
    renderTabs(); renderGrid();
  } else if (t.dataset.id !== undefined) {
    const id = t.dataset.id;
    if (picking) {
      const i = pick.indexOf(id);
      if (i >= 0) pick.splice(i, 1); else pick.push(id);
      renderGrid(); renderPick();
      return;
    }
    const busy = busyReason();
    if (busy) { G.toast(busy, "warn"); return; }
    G.send(activeIds().has(id) ? { t: "preset_remove", id } : { t: "preset_apply", id });
  } else if (t.dataset.rm !== undefined) {
    if (planRunning()) { G.toast("A test plan is running: stop it first.", "warn"); return; }
    G.send({ t: "preset_remove", id: t.dataset.rm });
  } else if (t.dataset.del !== undefined) {
    const p = byId(t.dataset.del);
    if (confirm(`Delete your preset '${p ? p.name : t.dataset.del}'?`)) G.send({ t: "preset_delete", id: t.dataset.del });
  } else if (t.dataset.unpick !== undefined) {
    pick.splice(+t.dataset.unpick, 1);
    renderGrid(); renderPick();
  } else if (t.id === "prRestore") {
    G.send({ t: "preset_restore" });
  } else if (t.id === "prPlanBtn") {
    if (planRunning()) { G.toast("A test plan is running already.", "warn"); return; }
    picking = !picking;
    if (!picking) pick = [];
    renderGrid(); renderPick(); if (!picking) { shownPlan = ""; renderPlan(); }
  } else if (t.id === "prPickCancel") {
    picking = false; pick = [];
    renderGrid(); renderPick(); shownPlan = ""; renderPlan();
  } else if (t.id === "prPlanGo") {
    if (auto()) { G.toast("Stop the autopilot first.", "warn"); return; }
    const ids = [];
    for (let k = 0; k < repeat; k++) ids.push(...pick);
    G.send({ t: "preset_plan", ids });
    picking = false; pick = [];
    renderGrid(); renderPick();
  } else if (t.id === "prPlanSkip") {
    G.send({ t: "preset_plan_skip" });
  } else if (t.id === "prPlanStop") {
    if (confirm("Stop the test plan? Settings go back to what they were before it.")) G.send({ t: "preset_plan_stop" });
  } else if (t.id === "prPlanClose") {
    G.send({ t: "preset_plan_stop" });
  } else if (t.id === "prSaveBtn") {
    saving = !saving;
    $("prSave").hidden = !saving;
    if (saving) $("prSaveName").focus();
  } else if (t.id === "prSaveCancel") {
    saving = false; $("prSave").hidden = true;
  } else if (t.id === "prReload") {
    G.send({ t: "preset_reload" });
  }
});
root.addEventListener("change", (e) => {
  if (e.target.id === "prRepeat") { repeat = +e.target.value || 1; renderPick(); }
});
$("prSave").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = $("prSaveName").value.trim();
  if (!name) { G.toast("Give the preset a name.", "warn"); return; }
  G.send({ t: "preset_save", name, description: $("prSaveDesc").value.trim() });
  $("prSaveName").value = ""; $("prSaveDesc").value = "";
  saving = false; $("prSave").hidden = true;
  tab = "My presets";
  try { localStorage.setItem("presetTab", tab); } catch (err) {}
});

/* ------------------------------------------------------------ data from the car */
async function fetchCatalog() {
  if (fetching) return;
  fetching = true;
  try {
    const r = await fetch("/api/presets", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    setCatalog(await r.json());
  } catch (e) {
    console.warn("presets: could not load the list", e);
  } finally {
    fetching = false;
  }
}
function setCatalog(c) {
  if (!c || !Array.isArray(c.presets)) return;
  catalog = c;
  pick = pick.filter((id) => byId(id));
  renderAll();
  shownActive = ""; shownPlan = "";
}

G.on("hello", (m) => { if (m.presets) setCatalog(m.presets); else fetchCatalog(); });
G.on("state", (m) => {
  const v = m.presets;
  if (!v) return;
  view = v;
  if (v.rev !== catalog.rev) fetchCatalog();
  const a = JSON.stringify(v.active), p = JSON.stringify(v.plan), busy = busyReason();
  if (a !== shownActive) { shownActive = a; renderActive(); renderTabs(); renderGrid(); }
  if (p !== shownPlan) { shownPlan = p; renderPlan(); renderActive(); }
  if (busy !== shownBusy) { shownBusy = busy; renderGrid(); }
  $("presetCard").classList.toggle("plan-on", planRunning());
});
})();
