// Launch-style product demo, filmed frame by frame with Playwright's fake clock so every
// animation lands on its frame no matter how slow the headless renderer is.
//
//   node demo/record_demo.js <photos_dir> <frames_dir>     (worker on :8000, web on :3000)
//   ffmpeg -framerate 30 -i <frames_dir>/f%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 18 demo.mp4
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const [PHOTOS, FRAMES] = process.argv.slice(2);
const API = "http://localhost:8000", WEB = "http://localhost:3000";
const W = 1440, H = 810, FPS = Number(process.env.FPS || 30); // a laptop-sized window, captured at 4/3 so frames are 1920 x 1080 and text stays readable
const files = (who) => fs.readdirSync(path.join(PHOTOS, who)).filter((f) => f.endsWith(".jpg")).sort().map((f) => path.join(PHOTOS, who, f));

// overlay: title cards, captions and a cursor, animated off the page's (fake) clock. Captions get their
// own strip under the app, so they never cover a photo.
const OVERLAY = () => {
  if (window.__demo) return; // client-side navigation keeps the document: inject once
  const css = document.createElement("style");
  css.textContent = `
    #demo-card{position:fixed;inset:0;z-index:9998;background:#fbfaf7;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:0;pointer-events:none;text-align:center;color:#1a1916}
    #demo-card h1{font-family:var(--font-serif),serif;font-size:104px;line-height:1;margin:0;letter-spacing:-1px}
    #demo-card p{font-family:var(--font-geist-sans),sans-serif;font-size:27px;color:#6f6a61;margin:22px 0 0;max-width:1000px;line-height:1.3}
    #demo-card small{font-family:var(--font-geist-mono),monospace;font-size:15px;color:#6f6a61;margin-top:32px;letter-spacing:.08em;text-transform:uppercase}
    main.fixed,div.fixed.inset-0{bottom:68px!important}
    #demo-strip{position:fixed;inset:auto 0 0;height:68px;z-index:9997;display:none;align-items:center;justify-content:center;background:#fbfaf7;color:#1a1916;border-top:1px solid #e7e3db;pointer-events:none}
    body:has(main.fixed) #demo-strip{display:flex}
    #demo-cap{font-family:var(--font-geist-sans),sans-serif;font-size:25px;letter-spacing:-.01em;opacity:0;white-space:nowrap}
    #demo-cur{position:fixed;left:0;top:0;z-index:9999;pointer-events:none;width:28px;height:28px;transform:translate(-4px,-2px)}`;
  document.head.appendChild(css);
  const card = Object.assign(document.createElement("div"), { id: "demo-card" });
  const cap = Object.assign(document.createElement("div"), { id: "demo-cap" });
  const cur = Object.assign(document.createElement("div"), { id: "demo-cur" });
  cur.innerHTML = '<svg viewBox="0 0 24 24" width="28" height="28"><path d="M3 2l7 19 2.6-7.6L20 11z" fill="#1a1916" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';
  const strip = Object.assign(document.createElement("div"), { id: "demo-strip" });
  strip.append(cap);
  document.body.append(card, strip, cur);
  const st = { card: [0, 0, 0], cap: [0, 0, 0], cur: { x: W0(), y: H0(), fx: 0, fy: 0, tx: 0, ty: 0, t0: 0, t1: 0 } };
  function W0() { return innerWidth * 0.62; } function H0() { return innerHeight * 0.55; }
  const fade = (el, s, now) => { const [on, t0, dur] = s; const k = Math.min(1, (now - t0) / dur); el.style.opacity = String(on ? k : 1 - k); };
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
  (function loop() {
    const now = performance.now();
    fade(card, st.card, now); fade(cap, st.cap, now);
    const c = st.cur, k = c.t1 > c.t0 ? Math.min(1, (now - c.t0) / (c.t1 - c.t0)) : 1, e = ease(k);
    c.x = c.fx + (c.tx - c.fx) * e; c.y = c.fy + (c.ty - c.fy) * e;
    cur.style.left = c.x + "px"; cur.style.top = c.y + "px";
    requestAnimationFrame(loop);
  })();
  st.cur.fx = st.cur.tx = W0(); st.cur.fy = st.cur.ty = H0();
  window.__demo = {
    card(html) { card.innerHTML = html; st.card = [1, performance.now(), 350]; },
    cardOff() { st.card = [0, performance.now(), 450]; },
    cap(text) { cap.textContent = text; st.cap = [1, performance.now(), 300]; },
    capOff() { st.cap = [0, performance.now(), 250]; },
    move(x, y, ms) { const c = st.cur; c.fx = c.x; c.fy = c.y; c.tx = x; c.ty = y; c.t0 = performance.now(); c.t1 = c.t0 + ms; },
    cursor(show) { cur.style.display = show ? "block" : "none"; },
  };
};

(async () => {
  fs.mkdirSync(FRAMES, { recursive: true });
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 4 / 3 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  // install() alone lets fake time keep flowing in real time; pausing makes runFor() the only clock
  await page.clock.install({ time: new Date("2026-07-20T12:00:00") });
  await page.clock.pauseAt(new Date("2026-07-20T12:00:01"));
  let f = 0;
  const film = async (secs) => {
    for (let i = 0; i < Math.round(secs * FPS); i++) {
      await page.clock.runFor(1000 / FPS);
      await page.screenshot({ path: path.join(FRAMES, `f${String(f++).padStart(5, "0")}.jpg`), type: "jpeg", quality: 90 });
    }
  };
  // advance app time without filming, while real network/worker work finishes
  const idle = async (realMs) => { const end = Date.now() + realMs; while (Date.now() < end) { await page.clock.runFor(200); await page.waitForTimeout(100); } };
  const demo = (fn, ...a) => page.evaluate(([fn, a]) => window.__demo[fn](...a), [fn, a]);
  const overlay = async () => { await page.evaluate(OVERLAY); };
  const point = async (loc, secs = 0.6) => {
    const b = await loc.boundingBox();
    await demo("move", b.x + b.width / 2, b.y + b.height / 2, secs * 1000);
    await film(secs + 0.15);
  };
  const press = async (loc, secs) => { await point(loc, secs); await loc.click(); };
  const btn = (name) => page.getByRole("button", { name, exact: true });
  const status = async (id) => (await fetch(`${API}/dumps/${id}/status`)).json();
  // real waiting only: the app's 2 s poll runs on the fake clock, so the new layout arrives on camera
  const waitSorted = async (id, photos) => { for (;;) { const s = await status(id); if (s.sorted === photos && !s.processing) return; await page.waitForTimeout(500); } };

  // ---- 1. title cards over the landing page ---------------------------------------------
  await page.goto(WEB);
  await idle(2500);
  await overlay();
  await demo("cursor", false);
  await demo("card", "<h1>dump.</h1><p>Everyone's photos from the trip, already sorted.</p>");
  await film(2.6);
  await demo("card", "<h1 style='font-size:76px'>3 friends. 1 weekend.</h1><p>192 photos in three different camera rolls, and nobody wants to sort them.</p>");
  await film(3);
  await demo("cardOff"); await demo("cursor", true);
  await film(0.6);

  // ---- 2. start a dump ----------------------------------------------------------------
  await press(page.getByRole("button", { name: "Start a dump" }), 0.8);
  await page.waitForURL(/\/d\//);
  const id = page.url().split("/d/")[1];
  await idle(2500);
  await overlay();
  await demo("cap", "Send one link. Everyone adds their camera roll.");
  await film(1.4);

  // ---- 3. three uploads, live re-sorting -------------------------------------------------
  const name = page.getByPlaceholder("Your name");
  let total = 0;
  const upload = async (who) => {
    await point(name, 0.5); await name.fill(who); await film(0.3);
    await point(btn("Add photos"), 0.5);
    const mine = files(who);
    await page.setInputFiles('input[type="file"]', mine);
    await waitSorted(id, (total += mine.length));
    await btn("Add photos").waitFor();
  };
  await upload("alex");
  await film(3.2);                                     // photos burst onto the map
  // autoplay starts when the first sort lands; stop it so the camera is in charge
  const stop = page.getByRole("button", { name: /playing through every view/ });
  await stop.waitFor({ state: "visible", timeout: 15000 });
  await stop.click();
  await page.getByRole("button", { name: /playing through every view/ }).waitFor({ state: "detached", timeout: 15000 });
  await demo("cap", "Every upload re-sorts the whole dump, live.");
  await upload("sam");
  await film(2.6);
  await upload("jordan");
  await film(2.8);

  // ---- 4. the five sorts ---------------------------------------------------------------
  const sorts = [
    ["Look", "Grouped by what's in the shot, and named for it.", 4],
    ["People", "Faces grouped by person. No tagging.", 3.2],
    ["Time", "Moments split and named on their own.", 3.8],
    ["Color", "Or line the whole trip up by color.", 3.4],
    ["Who shot it", "And see who took what.", 3.2],
  ];
  for (const [label, caption, secs] of sorts) {
    await demo("capOff"); await press(btn(label), 0.55);
    await demo("cap", caption); await film(secs);
    if (label === "People") {
      await demo("cap", "Name a face once, and it sticks.");
      for (const [person, called] of [["Person 1", "Diego"], ["Person 2", "Leo"]]) {
        await press(btn(person), 0.6);
        const box = page.getByLabel("Name this person");
        for (let k = 1; k <= called.length; k++) { await box.fill(called.slice(0, k)); await film(0.1); }
        await box.press("Enter"); await film(0.5);
      }
      await film(0.8);
    }
  }

  // ---- 5. search -------------------------------------------------------------------------
  await demo("capOff"); await press(btn("Look"), 0.5); await film(1.6);
  const find = page.getByPlaceholder("Find a photo…");
  await point(find, 0.5);
  await demo("cap", "Search the dump in plain words.");
  for (const part of ["s", "su", "sun", "suns", "sunse", "sunset", "sunset over the ocean"]) { await find.fill(part); await film(0.12); }
  await idle(1500); await film(2.6);
  await find.fill(""); await idle(800);

  // ---- 6. mosaic ---------------------------------------------------------------------------
  await demo("capOff"); await press(btn("Mosaic"), 0.6);
  await demo("cap", "One photo, rebuilt from all the others."); await film(5);

  // ---- 7. gallery + lightbox ------------------------------------------------------------
  await demo("capOff"); await press(btn("Gallery"), 0.6); await idle(1200);
  await press(btn("Time"), 0.5);
  await demo("cap", "A gallery that files itself."); await film(2.4);
  const tile = page.locator("main section button").nth(3);
  await press(tile, 0.6); await idle(800); await film(2.2);
  await page.keyboard.press("Escape"); await film(0.6);

  // ---- 8. carousel ------------------------------------------------------------------------
  await demo("capOff"); await press(btn("Carousel"), 0.6); await idle(2500);
  await demo("cap", "The 10 best shots, ready to post."); await film(1.4);
  await page.evaluate(() => document.activeElement && document.activeElement.blur()); // no focus ring on camera
  for (let k = 0; k < 3; k++) { await page.keyboard.press("ArrowRight"); await film(0.9); }
  await demo("cap", "Swap any slide in one tap.");
  await press(page.locator(".overflow-x-auto button").nth(4), 0.7); await film(1.6);

  // ---- 9. end card ------------------------------------------------------------------------
  await demo("capOff"); await demo("cursor", false);
  await demo("card", "<h1>dump.</h1><p>One link. Every camera roll. Sorted.</p><small>CLIP · face clustering · UMAP · three.js · Next.js · FastAPI</small>");
  await film(3.6);

  console.log(JSON.stringify({ frames: f, seconds: f / FPS, errors: errors.slice(0, 5) }));
  await browser.close();
})();
