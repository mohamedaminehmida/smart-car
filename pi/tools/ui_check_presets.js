// Browser check of the "Test presets" card [U] (development only, needs Node + Playwright: npm i playwright).
// At laptop and phone size: no console errors, no horizontal page scroll, a preset applied and shown with its
// changes, presets of two groups stacked, "Back to my settings", a user preset saved and deleted, a test plan picked,
// stepped (one autopilot run when the dev camera gives a line, else Skip) and stopped. Screenshots of the card.
//
//   python pi/server.py --dev --port 8737 --config /tmp/c.json --sessions /tmp/sessions
//   node pi/tools/ui_check_presets.js http://127.0.0.1:8737/ docs/screenshots
// (it saves a preset "UI check" in pi/presets/user.json and deletes it again)
const { chromium } = require("playwright");
const BASE = process.argv[2] || "http://127.0.0.1:8737/";
const OUT = process.argv[3] || ".";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const errors = [], results = [];
  const ok = (name, cond, extra = "") => { results.push(`${cond ? "PASS" : "FAIL"} ${name} ${extra}`); };
  for (const [label, vp] of [["laptop", { width: 1366, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
    const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: 1, isMobile: label === "phone", hasTouch: label === "phone" });
    const page = await ctx.newPage();
    page.on("console", (m) => { if (m.type() === "error") errors.push(`[${label}] console: ${m.text()}`); });
    page.on("pageerror", (e) => errors.push(`[${label}] pageerror: ${e.message}`));
    page.on("dialog", (d) => d.accept());
    await page.goto(BASE);
    await page.waitForFunction(() => window.G7 && window.G7.snap && window.G7.snap.presets, null, { timeout: 10000 });
    await page.waitForSelector("#prGrid .pr-btn", { timeout: 10000 });
    await page.evaluate(() => window.G7.send({ t: "preset_restore" }));       // start from the user's settings
    await sleep(500);
    const snapCfg = () => page.evaluate(() => window.G7.cfg);
    const before = await snapCfg();

    const tabs = await page.$$eval("#prTabs button", (els) => els.map((e) => e.textContent));
    ok(`${label}: group tabs`, tabs.length >= 7 && tabs.includes("Tape detection") && tabs.includes("My presets"), JSON.stringify(tabs));
    await page.click('#prTabs button[data-tab="Tape detection"]');
    await sleep(150);
    const n = await page.$$eval("#prGrid .pr-btn", (els) => els.length);
    ok(`${label}: preset buttons`, n >= 4, `(${n})`);
    const tip = await page.getAttribute('#prGrid .pr-btn[data-id="tape_loose"]', "title");
    ok(`${label}: tooltip = description`, /weaker tape/i.test(tip || ""), `(${(tip || "").slice(0, 40)})`);

    // apply one preset: highlighted, its changes listed, the setting changed
    await page.click('#prGrid .pr-btn[data-id="tape_loose"]');
    await page.waitForFunction(() => window.G7.cfg.tape_min_score === 0.6, null, { timeout: 4000 }).catch(() => {});
    await sleep(300);
    ok(`${label}: preset applied`, (await snapCfg()).tape_min_score === 0.6);
    ok(`${label}: button highlighted`, await page.$eval('#prGrid .pr-btn[data-id="tape_loose"]', (b) => b.classList.contains("on")));
    const changes = await page.textContent("#prActive").catch(() => "");
    ok(`${label}: changes shown (old -> new)`, /minimum score/.test(changes) && /0\.9/.test(changes) && /0\.6/.test(changes));
    ok(`${label}: header tag`, /Looser/.test(await page.textContent("#prTag")));

    // a preset of another group stacks
    await page.click('#prTabs button[data-tab="Speed"]');
    await sleep(150);
    await page.click('#prGrid .pr-btn[data-id="speed_guide_025"]');
    await page.waitForFunction(() => document.querySelectorAll("#prActive .pr-chip").length === 2, null, { timeout: 4000 }).catch(() => {});
    ok(`${label}: two groups stacked`, (await page.$$eval("#prActive .pr-chip", (e) => e.length)) === 2);
    await page.locator("#presetCard").screenshot({ path: `${OUT}/presets-${label}.png` });
    let hs = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    ok(`${label}: no horizontal page scroll`, hs <= 0, `(${hs}px)`);

    // back to my settings
    await page.click("#prRestore");
    await page.waitForFunction(() => !window.G7.snap.presets.active, null, { timeout: 4000 }).catch(() => {});
    await sleep(300);
    const after = await snapCfg();
    ok(`${label}: back to my settings`, after.tape_min_score === before.tape_min_score && after.guide_speed_mps === before.guide_speed_mps
      && await page.isHidden("#prActive"));

    if (label === "laptop") {
      // save current settings as a preset, then delete it
      await page.click("#prSaveBtn");
      await page.fill("#prSaveName", "UI check");
      await page.fill("#prSaveDesc", "saved by tools/ui_check_presets.js");
      await page.click('#prSave button[type="submit"]');
      await page.waitForSelector('#prGrid .pr-btn[data-id="user_ui_check"]', { timeout: 5000 }).catch(() => {});
      ok("user preset saved and shown in My presets", await page.isVisible('#prGrid .pr-btn[data-id="user_ui_check"]'));
      await page.click('#prGrid .pr-del[data-del="user_ui_check"]').catch(() => {});
      await page.waitForSelector('#prGrid .pr-btn[data-id="user_ui_check"]', { state: "detached", timeout: 5000 }).catch(() => {});
      ok("user preset deleted", !(await page.isVisible('#prGrid .pr-btn[data-id="user_ui_check"]')));

      // test plan: pick two presets, start, one run (or skip), stop
      await page.click("#prPlanBtn");
      await page.click('#prTabs button[data-tab="Autopilot model"]');
      await page.click('#prGrid .pr-btn[data-id="model_hybrid"]');
      await page.click('#prGrid .pr-btn[data-id="model_stanley"]');
      ok("plan pick numbers", (await page.$$eval("#prGrid .pr-num", (e) => e.map((x) => x.textContent))).join() === "1,2");
      await page.click("#prPlanGo");
      await page.waitForFunction(() => window.G7.snap.presets.plan && window.G7.snap.presets.plan.state === "running", null, { timeout: 4000 }).catch(() => {});
      await sleep(300);
      ok("plan started, step 1 applied", (await snapCfg()).auto_model === "hybrid" && /run 1 of 2/.test(await page.textContent("#prPlan")));
      await page.locator("#presetCard").screenshot({ path: `${OUT}/presets-plan-laptop.png` });
      await page.click("#btnAuto");
      // the autopilot may engage a little later (the simulated car finds its line): wait up to 3 s before choosing
      await page.waitForFunction(() => window.G7.snap.mode === "auto", null, { timeout: 3000 }).catch(() => {});
      if (await page.evaluate(() => window.G7.snap.mode === "auto")) {
        await sleep(3500);
        await page.keyboard.press("KeyP");
        await page.waitForFunction(() => window.G7.snap.presets.plan.i === 1, null, { timeout: 6000 }).catch(() => {});
        await page.waitForFunction(() => window.G7.cfg.auto_model === "stanley", null, { timeout: 3000 }).catch(() => {});
        ok("run ends -> next preset", (await snapCfg()).auto_model === "stanley", "(autopilot run)");
      } else {
        await page.click("#prPlanSkip");
        await page.waitForFunction(() => window.G7.snap.presets.plan.i === 1, null, { timeout: 4000 }).catch(() => {});
        // the settings message follows the state message: wait for it too
        await page.waitForFunction(() => window.G7.cfg.auto_model === "stanley", null, { timeout: 3000 }).catch(() => {});
        ok("skip -> next preset", (await snapCfg()).auto_model === "stanley", "(no line from the dev camera: skipped)");
      }
      await sleep(500);
      await page.locator("#presetCard").screenshot({ path: `${OUT}/presets-plan-step2-laptop.png` });
      await page.click("#prPlanStop");
      await page.waitForFunction(() => window.G7.snap.presets.plan.state === "stopped", null, { timeout: 4000 }).catch(() => {});
      await sleep(300);
      ok("plan stopped, settings restored", (await snapCfg()).auto_model === before.auto_model);
      await page.click("#prPlanClose");
      await page.waitForFunction(() => !window.G7.snap.presets.plan, null, { timeout: 4000 }).catch(() => {});
      ok("plan closed", await page.isHidden("#prPlan"));
      await page.screenshot({ path: `${OUT}/console-laptop-presets.png` });
    } else {
      await page.locator("#presetCard").scrollIntoViewIfNeeded();
      await page.screenshot({ path: `${OUT}/presets-phone-view.png` });
      hs = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      ok("phone: still no horizontal scroll", hs <= 0, `(${hs}px)`);
    }
    await ctx.close();
  }
  await browser.close();
  console.log(results.join("\n"));
  console.log(errors.length ? "ERRORS:\n" + errors.join("\n") : "no console errors");
  if (results.some((r) => r.startsWith("FAIL")) || errors.length) process.exitCode = 1;
})().catch((e) => { console.error(e); process.exit(1); });
