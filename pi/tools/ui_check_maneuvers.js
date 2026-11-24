// Browser check of the manoeuvre controls [M] (development only, needs Node + Playwright):
//   python pi/server.py --sim --port 8737 --config /tmp/c.json --sessions /tmp/sessions
//   node pi/tools/ui_check_maneuvers.js http://127.0.0.1:8737/ [screenshot folder]
// The "Join a line" button and key J, the obstacle mode chips (a Param), the live status line, at laptop and phone
// size, without console errors.
const { chromium } = require("playwright");
const BASE = process.argv[2] || "http://127.0.0.1:8737/";
const OUT = process.argv[3] || ".";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const errors = [], results = [];
  const ok = (name, cond, extra = "") => results.push(`${cond ? "PASS" : "FAIL"} ${name} ${extra}`);
  for (const [label, vp] of [["laptop", { width: 1366, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
    const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: 1, isMobile: label === "phone", hasTouch: label === "phone" });
    const page = await ctx.newPage();
    page.on("console", (m) => { if (m.type() === "error") errors.push(`[${label}] console: ${m.text()}`); });
    page.on("pageerror", (e) => errors.push(`[${label}] pageerror: ${e.message}`));
    await page.goto(BASE);
    await page.waitForFunction(() => window.G7 && window.G7.snap && window.G7.cfg, null, { timeout: 10000 });
    await sleep(600);
    ok(`${label}: controls present`, await page.isVisible("#btnJoin") && await page.isVisible("#manObst"));
    const hs = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    ok(`${label}: no horizontal page scroll`, hs <= 0, `(${hs}px)`);
    // obstacle mode chips write the Param and show it
    await page.click('#manObst button[data-v="bypass"]');
    await page.waitForFunction(() => window.G7.cfg.obstacle_action === "bypass", null, { timeout: 3000 }).catch(() => {});
    ok(`${label}: Go around sets the Param`, await page.evaluate(() => window.G7.cfg.obstacle_action) === "bypass");
    await sleep(300);
    ok(`${label}: Go around chip is lit`, await page.evaluate(() => document.querySelector('#manObst button[data-v="bypass"]').classList.contains("on")));
    await page.click('#manObst button[data-v="wait"]');
    await page.waitForFunction(() => window.G7.cfg.obstacle_action === "wait", null, { timeout: 3000 }).catch(() => {});
    ok(`${label}: Wait puts it back`, await page.evaluate(() => window.G7.cfg.obstacle_action) === "wait");
    // Join a line: starts the manoeuvre (the autopilot mode), shows its status, a second press stops it
    if (label === "laptop") await page.keyboard.press("KeyJ"); else await page.click("#btnJoin");
    const started = await page.waitForFunction(() => window.G7.snap.maneuver && window.G7.snap.maneuver.active === "join", null, { timeout: 4000 })
      .then(() => true).catch(() => false);
    ok(`${label}: Join a line starts`, started);
    await sleep(500);
    const st = await page.textContent("#manStatus");
    ok(`${label}: status line shows it`, /Join a line/.test(st) && !(await page.getAttribute("#manStatus", "hidden")), `(${st})`);
    ok(`${label}: mode tag is AUTOPILOT`, /AUTOPILOT/.test(await page.textContent("#modeTag")));
    await page.screenshot({ path: `${OUT}/maneuvers-${label}.png`, fullPage: label !== "laptop" });
    await page.click("#btnJoin");
    const stopped = await page.waitForFunction(() => window.G7.snap.mode !== "auto" && !window.G7.snap.maneuver.active, null, { timeout: 4000 })
      .then(() => true).catch(() => false);
    ok(`${label}: second press stops it`, stopped);
    const hs2 = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    ok(`${label}: still no horizontal scroll`, hs2 <= 0, `(${hs2}px)`);
    await ctx.close();
  }
  await browser.close();
  console.log(results.join("\n"));
  console.log(errors.length ? errors.join("\n") : "no console errors");
  process.exit(results.some((r) => r.startsWith("FAIL")) || errors.length ? 1 : 0);
})();
