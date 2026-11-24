// Browser check of the console (development only, needs Node + Playwright: npm i playwright).
// Screenshots at laptop, tablet and phone size, no console errors, and the main controls clicked through
// (autopilot, sessions list + zip downloads, tuning search / reset, calibration dialog, Space = e-stop,
// help, views, a second console taking control).
//
//   python pi/server.py --dev --port 8737 --config /tmp/c.json --sessions /tmp/sessions   # with >= 1 recorded run
//   node pi/tools/ui_check.js http://127.0.0.1:8737/ docs/screenshots
const { chromium } = require("playwright");
const BASE = process.argv[2] || "http://127.0.0.1:8737/";
const OUT = process.argv[3] || ".";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  const results = [];
  const ok = (name, cond, extra = "") => { results.push(`${cond ? "PASS" : "FAIL"} ${name} ${extra}`); };
  for (const [label, vp] of [["laptop", { width: 1366, height: 900 }], ["tablet", { width: 900, height: 1180 }], ["phone", { width: 390, height: 844 }]]) {
    const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: 1, isMobile: label === "phone", hasTouch: label !== "laptop" });
    const page = await ctx.newPage();
    page.on("console", (m) => { if (m.type() === "error") errors.push(`[${label}] console: ${m.text()}`); });
    page.on("pageerror", (e) => errors.push(`[${label}] pageerror: ${e.message}`));
    await page.goto(BASE);
    await page.waitForFunction(() => window.G7 && window.G7.snap, null, { timeout: 10000 });
    await page.waitForSelector("#sessList .sess-item", { timeout: 10000 }).catch(() => {});
    await sleep(1200);
    const hscroll = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    ok(`${label}: no horizontal page scroll`, hscroll <= 0, `(${hscroll}px)`);
    await page.screenshot({ path: `${OUT}/console-${label}.png`, fullPage: label !== "laptop" });
    if (label !== "laptop") await page.screenshot({ path: `${OUT}/console-${label}-top.png` });
    if (label !== "laptop") { await ctx.close(); continue; }

    // sessions card lists the fake session
    const n = await page.$$eval("#sessList .sess-item", (els) => els.length);
    ok("sessions card lists sessions", n >= 1, `(${n})`);
    const badge = await page.textContent("#sessList .sess-item .badge").catch(() => null);
    ok("session end badge", !!badge, `(${badge})`);
    const href = await page.getAttribute("#sessList .sess-item a.mini", "href");
    const resp = await page.request.get(new URL(href, BASE).toString());
    const body = await resp.body();
    ok("session download is a zip", resp.ok() && body.slice(0, 2).toString() === "PK", `(${resp.status()} ${body.length} bytes)`);
    const all = await page.request.get(new URL("/api/sessions/download-all?n=5", BASE).toString());
    ok("download-all zip", all.ok() && (await all.body()).slice(0, 2).toString() === "PK");

    // autopilot toggle: without a steady line it refuses with a toast; the synthetic dev camera shows a line, so
    // it may engage: then a session must be recording, and switching off must save it.
    const before = await page.$$eval("#sessList .sess-item", (els) => els.length);
    await page.click("#btnAuto");
    // off the Line view the head goes there first and the autopilot starts once the line is steady (or gives up after 4 s)
    let engaged = false;
    const toasts = [];
    for (let i = 0; i < 30 && !engaged; i++) {          // up to 6 s; toasts fade, so collect them while waiting
      await sleep(200);
      for (const t of await page.$$eval(".toast", (els) => els.map((e) => e.textContent))) if (!toasts.includes(t)) toasts.push(t);
      engaged = await page.evaluate(() => window.G7.snap.mode === "auto");
    }
    if (!engaged) {
      ok("autopilot refuses without a line", toasts.some((t) => /No steady line|sees no steady line/i.test(t)), JSON.stringify(toasts.slice(-2)));
      const sub = await page.textContent("#autoSub");
      ok("autopilot subtitle shows the line state", /tape|Ready/.test(sub), `(${sub})`);
    } else {
      await sleep(1500);
      const rec = await page.evaluate(() => window.G7.snap.session && window.G7.snap.session.active);
      ok("engaged autopilot records a session", !!rec, JSON.stringify(rec));
      ok("REC shown in the header", /REC/.test(await page.textContent("#stRec b")));
      await page.screenshot({ path: `${OUT}/console-laptop-recording.png` });
      if (await page.evaluate(() => window.G7.snap.mode === "auto")) await page.keyboard.press("KeyP");
      await page.waitForFunction((n) => document.querySelectorAll("#sessList .sess-item:not(.active)").length > n, before, { timeout: 8000 })
        .then(() => ok("finished session appears in the list", true))
        .catch(() => ok("finished session appears in the list", false));
    }

    // status strip
    const mode = await page.textContent("#stMode b");
    ok("status strip mode", /Manual|Stopped|Autopilot/.test(mode), `(${mode})`);

    // tuning opens, search filters, reset button
    await page.click(".tune > details > summary");
    await sleep(200);
    const groups = await page.$$eval("#tuning .tgroup", (els) => els.length);
    ok("tuning groups built", groups > 5, `(${groups})`);
    await page.fill("#tuneSearch", "tape width");
    await sleep(200);
    const visible = await page.$$eval("#tuning .trow", (els) => els.filter((e) => !e.hidden && e.offsetParent).length);
    ok("tuning search filters", visible > 0 && visible < 12, `(${visible} rows)`);
    await page.screenshot({ path: `${OUT}/console-laptop-tuning.png`, fullPage: true });
    // change a value through the slider and reset it
    await page.fill("#tuneSearch", "Command smoothing");
    await sleep(200);
    await page.$eval('#tuning .trow[data-key="steer_smooth"] input[type=range]', (el) => { el.value = 0.9; el.dispatchEvent(new Event("input")); });
    await sleep(600);
    const changed = await page.$eval('#tuning .trow[data-key="steer_smooth"]', (el) => el.classList.contains("changed"));
    ok("changed setting is flagged", changed);
    await page.click('#tuning .trow[data-key="steer_smooth"] .treset');
    await sleep(600);
    const back = await page.evaluate(() => window.G7.cfg.steer_smooth);
    ok("reset button restores the default", Math.abs(back - 0.55) < 1e-6, `(${back})`);
    await page.fill("#tuneSearch", "");
    await page.keyboard.press("Escape");

    // calibration dialog opens (the button is shown for metric detectors)
    const calibVisible = await page.isVisible("#btnCalibCam");
    if (calibVisible) {
      await page.click("#btnCalibCam");
      await sleep(400);
      ok("calibration dialog opens", await page.$eval("#calibDlg", (d) => d.open));
      await page.screenshot({ path: `${OUT}/console-laptop-calib.png` });
      // Space must still trigger the emergency stop with the dialog open
      await page.keyboard.press("Space");
      await sleep(500);
      ok("Space = e-stop even with a dialog open", await page.evaluate(() => window.G7.snap.estop));
      await page.click("#cCancel");
    } else ok("calibration button visible", false);
    await sleep(300);
    // re-arm
    await page.keyboard.press("KeyR");
    await sleep(500);
    ok("re-arm with R", !(await page.evaluate(() => window.G7.snap.estop)));

    // help dialog
    await page.click("#btnHelp");
    await sleep(200);
    ok("help dialog opens", await page.$eval("#help", (d) => d.open));
    await page.keyboard.press("Escape");

    // views
    await page.keyboard.press("Digit4");
    await sleep(800);
    ok("pipeline view", (await page.getAttribute("#feed", "src")).includes("/stream/pipeline"));
    await page.keyboard.press("Digit2");

    // second console = viewer; take control
    const page2 = await ctx.newPage();
    page2.on("pageerror", (e) => errors.push(`[viewer] pageerror: ${e.message}`));
    await page2.goto(BASE);
    await page2.waitForFunction(() => window.G7 && window.G7.snap);
    await sleep(800);
    ok("newest console drives", await page.isVisible("#viewerBar"));
    
    await page.click("#btnTake");
    await sleep(600);
    ok("take control", !(await page.isVisible("#viewerBar")) && (await page2.isVisible("#viewerBar")));
    await page2.close();
    await ctx.close();
  }
  await browser.close();
  console.log(results.join("\n"));
  console.log(errors.length ? "ERRORS:\n" + errors.join("\n") : "no console errors");
})().catch((e) => { console.error(e); process.exit(1); });
