/* Manoeuvres [M] (car/maneuvers.py): the "Join a line" button (key J), the obstacle mode (wait / go around) and the
   live status of a running manoeuvre. Uses the globals of app.js (G7.on, send, setParam). */
(() => {
"use strict";
const G = window.G7;
if (!G) { console.error("maneuvers.js: app.js must be loaded first"); return; }
const $ = G.$;
const btn = $("btnJoin"), chips = $("manObst"), status = $("manStatus");
if (!btn || !chips || !status) return;

const PHASE = {
  confirm: "checking the obstacle", scan: "looking for an arrow on it", reverse: "backing up to make room",
  settle: "stopping", swing: "going around", look: "looking around for the tape", turn: "turning to look elsewhere",
  approach: "driving onto the tape", failed: "stopped",
};

function join() {
  const m = G.snap;
  if (m && m.maneuver && m.maneuver.active) G.send({ t: "autopilot", on: false });   // a second press stops it
  else G.send({ t: "join_line" });
}
btn.onclick = join;
window.addEventListener("keydown", (e) => {
  if (e.code !== "KeyJ" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  join();
});
chips.querySelectorAll("button").forEach((b) => {
  b.onclick = () => G.setParam("obstacle_action", b.dataset.v);
});

function onState(m) {
  const man = m.maneuver || {};
  const cfg = G.cfg || {};
  chips.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === (cfg.obstacle_action || "wait")));
  btn.classList.toggle("on", man.active === "join");
  btn.disabled = !!m.estop || (m.mode === "auto" && !man.active);
  if (man.active) {
    const what = man.active === "bypass" ? "Obstacle" : "Join a line";
    const side = man.side ? ` · passing on the ${man.side}${man.side_source === "arrow" ? " (arrow)" : man.side_source === "default" ? " (no arrow)" : ""}` : "";
    status.hidden = false;
    status.className = "man-status run";
    status.textContent = `${what}: ${man.note || PHASE[man.phase] || man.phase}${side}`;
    const sub = $("autoSub");
    if (sub) sub.textContent = `${what}: ${PHASE[man.phase] || man.phase}`;
  } else if (man.last) {
    status.hidden = false;
    status.className = "man-status " + (man.last.ok ? "ok" : "bad");
    const what = man.last.kind === "bypass" ? "Obstacle" : "Join a line";
    status.textContent = man.last.ok ? `${what}: done in ${man.last.secs} s${man.last.side ? `, passed on the ${man.last.side}` : ""}`
                                     : `${what}: ${man.last.result}`;
  } else {
    status.hidden = true;
  }
}
G.on("state", onState);
})();
