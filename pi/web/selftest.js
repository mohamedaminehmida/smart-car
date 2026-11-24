/* "Check my setup" ([C], round 5): the dialog #selfTestDlg and the console button #btnSelfTest. The test runs on the
   car (car/selftest.py); this file sends {"t": "self_test"} and shows m.self_test from every "state" message.
   Also the styles of [C]'s parts of the calibration dialog (pre-check, review), kept here so that app.css / style.css
   need no change. Uses the globals app.js exposes (window.G7). */
(() => {
"use strict";
const G = window.G7;
const $ = G.$;

const css = `
.cal-pre { border: 1px solid var(--line); border-radius: 10px; padding: 8px 12px; margin: 0 0 10px; background: var(--well, #0b1120); }
.cal-pre-head { display: flex; align-items: center; gap: 8px; font-size: 13.5px; }
.cal-light { width: 14px; height: 14px; border-radius: 50%; background: var(--muted); box-shadow: 0 0 0 3px rgba(255,255,255,.05); }
.cal-pre[data-verdict="green"] .cal-light { background: var(--green); box-shadow: 0 0 10px var(--green); }
.cal-pre[data-verdict="amber"] .cal-light { background: var(--amber); box-shadow: 0 0 10px var(--amber); }
.cal-pre[data-verdict="red"] .cal-light { background: var(--red); box-shadow: 0 0 10px var(--red); }
.cal-pre-items, .st-items, .cal-explain { list-style: none; margin: 6px 0 0; padding: 0; font-size: 12.5px; }
.cal-pre-items li, .st-items li { padding: 1px 0 1px 20px; position: relative; color: var(--text); }
.cal-pre-items li::before, .st-items li::before { content: "\\2713"; position: absolute; left: 0; color: var(--green); }
.cal-pre-items li.warn::before, .st-items li.warn::before { content: "!"; color: var(--amber); font-weight: 700; left: 4px; }
.cal-pre-items li.bad::before, .st-items li.fail::before { content: "\\2717"; color: var(--red); }
.st-items li.ask::before { content: "?"; color: var(--cyan); font-weight: 700; left: 4px; }
.st-items li.info::before, .st-items li.skip::before { content: "-"; color: var(--muted); left: 4px; }
.st-items li small { display: block; color: var(--amber); }
#calibDlg p.cal-pre-todo { margin: 6px 0 0; color: var(--text); font-size: 13px; }
.cal-pre[data-verdict="red"] .cal-pre-todo { color: var(--amber) !important; }
.smart-checks li.warn::before { content: "!"; color: var(--amber); font-weight: 700; left: 4px; }
.smart-checks li.warn small { color: var(--muted); }
.cal-explain li { padding: 2px 0; color: var(--muted); }
.cal-review { margin-top: 8px; border-top: 1px solid var(--line); padding-top: 8px; }
.cal-review b.ok { color: var(--green); } .cal-review b.bad { color: var(--red); }
.cal-review-btns { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
.cal-review-btns .wide-btn { margin-top: 0; }
.cal-review-btns .primary { border-color: var(--green); color: var(--green); }
.cal-more { margin-top: 6px; font-size: 12.5px; color: var(--muted); }
.cal-more summary { cursor: pointer; }
.cal-log { margin-top: 6px; }
#selfTestDlg { max-width: 640px; }
#selfTestDlg p { font-size: 13px; color: var(--muted); }
#selfTestDlg .cal-bar { margin-top: 10px; }
.st-verdict { font-size: 14px; color: var(--text) !important; }
`;
const st = document.createElement("style");
st.textContent = css;
document.head.appendChild(st);

const dlg = $("selfTestDlg");
let last = null;

function render(s) {
  const running = !!(s && s.running);
  $("stRun").textContent = running ? "Stop" : (s ? "Run again" : "Run the test");
  $("stPhase").textContent = running ? `${s.phase}...` : "";
  $("stBar").style.width = (running ? Math.round((s.progress || 0) * 100) : 0) + "%";
  $("stVerdict").textContent = s && !running ? s.verdict : running ? "Testing: do not touch the car." : "";
  $("stItems").innerHTML = ((s && s.items) || []).map((i) => `<li class="${i.state}"><b>${G.esc(i.name)}</b>: ${G.esc(i.text)}`
    + (i.fix ? `<small>${G.esc(i.fix)}</small>` : "") + "</li>").join("");
}

$("btnSelfTest").onclick = () => { render(last); dlg.showModal(); };
$("stClose").onclick = () => dlg.close();
$("stRun").onclick = () => {
  if (last && last.running) { G.send({ t: "self_test_cancel" }); return; }
  const motors = $("stMotors").checked;
  if (motors && !window.confirm("The motors will turn for half a second. Is the car on a box, with its wheels OFF the ground?")) return;
  G.send({ t: "self_test", motors, wheels_off: motors });
};

document.addEventListener("g7:state", (e) => {
  last = e.detail.self_test || null;
  if (dlg.open) render(last);
});
})();
