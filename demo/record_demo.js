// The portfolio loop: 30 silent seconds that open on the photos sorting themselves and end where they
// began. Filmed frame by frame with Playwright's fake clock, so every animation lands on its frame no
// matter how slow the headless renderer is. Only the waits for the worker are cut.
//
//   node demo/record_demo.js <photos_dir> <frames_dir>     (worker on :8000, web on :3000)
//   ffmpeg -framerate 30 -i <frames_dir>/f%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 20 demo.mp4
//
// <photos_dir> holds one folder per friend: alex and jordan open the dump, sam joins live. FPS=3 makes a quick draft.
const { chromium } = require("playwright");
const crypto = require("crypto");
const fs = require("fs");
const path = require("path");

const [PHOTOS, FRAMES] = process.argv.slice(2);
const API = "http://localhost:8000", WEB = "http://localhost:3000";
const W = 1440, H = 810, FPS = Number(process.env.FPS || 30); // captured at 4/3: 1920 x 1080
const PICTURE = "alex/IMG_0115.jpg"; // what the mosaic draws: palms at sunset (left alone, the app picks a face)
const files = (who) => fs.readdirSync(path.join(PHOTOS, who)).filter((f) => f.endsWith(".jpg")).sort().map((f) => path.join(PHOTOS, who, f));

// captions in their own strip under the app (so they never cover a photo), a cursor, and a still that
// fades in at the end to close the loop; all animated off the page's (fake) clock
const OVERLAY = () => {
  const css = document.createElement("style");
  css.textContent = `
    main.fixed{bottom:84px!important}
    #demo-strip{position:fixed;inset:auto 0 0;height:84px;z-index:9997;display:flex;align-items:center;justify-content:center;background:#fbfaf7;color:#1a1916;border-top:1px solid #e7e3db;pointer-events:none}
    #demo-cap{font-family:var(--font-geist-sans),sans-serif;font-size:34px;font-weight:500;letter-spacing:-.02em;white-space:nowrap}
    #demo-still{position:fixed;inset:0;z-index:10000;width:100%;height:100%;opacity:0;pointer-events:none}
    #demo-cur{position:fixed;left:0;top:0;z-index:9999;pointer-events:none;width:32px;height:32px;transform:translate(-4px,-2px);display:none}`;
  document.head.appendChild(css);
  const el = (tag, id) => Object.assign(document.createElement(tag), { id });
  const strip = el("div", "demo-strip"), cap = el("div", "demo-cap"), still = el("img", "demo-still"), cur = el("div", "demo-cur");
  cur.innerHTML = '<svg viewBox="0 0 24 24" width="32" height="32"><path d="M3 2l7 19 2.6-7.6L20 11z" fill="#1a1916" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';
  strip.append(cap);
  document.body.append(strip, still, cur);
  const now = () => performance.now();
  let capAt = -1e9, stillAt = Infinity;
  const c = { x: innerWidth * 0.55, y: innerHeight * 0.6, fx: 0, fy: 0, tx: 0, ty: 0, t0: 0, t1: 0 };
  [c.fx, c.fy] = [c.tx, c.ty] = [c.x, c.y];
  const clamp = (v) => Math.min(1, Math.max(0, v));
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
  (function loop() {
    cap.style.opacity = String(clamp((now() - capAt) / 200));
    still.style.opacity = String(clamp((now() - stillAt) / 400));
    const e = ease(c.t1 > c.t0 ? clamp((now() - c.t0) / (c.t1 - c.t0)) : 1);
    c.x = c.fx + (c.tx - c.fx) * e; c.y = c.fy + (c.ty - c.fy) * e;
    cur.style.left = c.x + "px"; cur.style.top = c.y + "px";
    requestAnimationFrame(loop);
  })();
  window.__demo = {
    cap(text) { cap.textContent = text; capAt = now(); },
    still(src) { still.src = src; stillAt = now(); return still.decode(); },
    move(x, y, ms) { c.fx = c.x; c.fy = c.y; c.tx = x; c.ty = y; c.t0 = now(); c.t1 = c.t0 + ms; },
    cursor() { cur.style.display = "block"; },
  };
};

(async () => {
  fs.mkdirSync(FRAMES, { recursive: true });
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 4 / 3 });
  const errors = [], marks = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

  let f = 0;
  const frame = (n) => path.join(FRAMES, `f${String(n).padStart(5, "0")}.jpg`);
  /** Film `secs` of video; `rate` > 1 plays the app a little faster than life. */
  const film = async (secs, rate = 1) => {
    for (let i = 0; i < Math.round(secs * FPS); i++) {
      await page.clock.runFor((1000 / FPS) * rate);
      await page.screenshot({ path: frame(f++), type: "jpeg", quality: 92 });
    }
  };
  const mark = (name) => marks.push(`${(f / FPS).toFixed(1)}s ${name}`);
  // small steps of app time with real time in between, for network answers to land; never filmed
  const settle = async (ms) => { for (let t = 0; t < ms; t += 50) { await page.clock.runFor(50); await page.waitForTimeout(40); } };
  const demo = (fn, ...a) => page.evaluate(([fn, a]) => window.__demo[fn](...a), [fn, a]);
  const point = async (loc, secs = 0.4) => {
    const b = await loc.boundingBox();
    await demo("move", b.x + Math.min(b.width / 2, 60), b.y + b.height / 2, secs * 1000);
    await film(secs + 0.07);
  };
  const press = async (loc, secs) => { await point(loc, secs); await loc.click(); };
  const btn = (name) => page.getByRole("button", { name, exact: true });
  // the panel is closed for the opening, so its buttons are pressed from script
  const jump = (name) => page.evaluate((name) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name).click(), name);
  const waitSorted = async (id, photos) => {
    for (;;) {
      // a busy worker (first model load) can drop a status check; just ask again
      const s = await fetch(`${API}/dumps/${id}/status`).then((r) => r.json(), () => null);
      if (s?.error) throw new Error(s.error);
      if (s?.sorted === photos && !s.processing) return;
      await page.waitForTimeout(500);
    }
  };

  // ---- before the camera rolls: two friends' photos are already in -------------------------------
  const { id } = await (await fetch(`${API}/dumps`, { method: "POST" })).json();
  let total = 0;
  for (const who of ["alex", "jordan"]) {
    const body = new FormData();
    body.set("uploader", who);
    for (const p of files(who)) body.append("files", new Blob([fs.readFileSync(p)], { type: "image/jpeg" }), path.basename(p));
    await fetch(`${API}/dumps/${id}/photos`, { method: "POST", body });
    total += files(who).length;
  }
  await waitSorted(id, total);

  // install() alone lets fake time keep flowing in real time; pausing makes runFor() the only clock
  await page.clock.install({ time: new Date("2026-07-20T12:00:00") });
  await page.clock.pauseAt(new Date("2026-07-20T12:00:01"));
  // hold the thumbnails back until the stage is set: the pile starts sorting once they are all in
  let release;
  const held = new Promise((r) => { release = r; });
  await page.route("**/thumbs/**", async (route) => { await held; await route.continue(); });
  const picture = crypto.createHash("sha1").update(fs.readFileSync(path.join(PHOTOS, PICTURE))).digest("hex").slice(0, 12); // the worker's photo id
  await page.route("**/mosaic/*/plan*", (route) => route.continue({ url: route.request().url().replace(/mosaic\/[^/]+/, `mosaic/${picture}`) }));
  let thumbs = 0;
  page.on("requestfinished", (r) => { if (r.url().includes("/thumbs/")) thumbs++; });
  await page.goto(`${WEB}/d/${id}`);
  await page.evaluate(OVERLAY);
  await page.locator("canvas").waitFor({ state: "attached" });
  await page.keyboard.press("\\");
  await demo("cap", "Drop in your photos. They sort themselves.");
  await settle(1500);
  release();
  while (thumbs < total) await page.waitForTimeout(50);
  await page.waitForTimeout(300);

  // ---- 1. the first seven seconds: pile -> sorted -> people -> one picture ------------------------
  await film(2.8, 1.1); mark("sorted by look");
  await demo("cap", "By who's in them.");
  await jump("People"); await film(2.2, 1.1); mark("people");
  await demo("cap", "Or all of them, as one picture.");
  await jump("Look"); await jump("Mosaic"); await film(2.1, 1.1); // Look first: that's where it folds back to
  await page.keyboard.press("\\"); await film(0.6); mark("mosaic");

  // ---- 2. a friend adds theirs, live ---------------------------------------------------------------
  await demo("cursor");
  await jump("Map");
  await demo("cap", "Friends add theirs with one link.");
  await page.getByPlaceholder("Your name").evaluate((el) => { el.value = "sam"; });
  await film(1.6, 1.15);
  await point(btn("Add photos"), 0.45);
  const mine = files("sam");
  await page.setInputFiles('input[type="file"]', mine);
  await waitSorted(id, (total += mine.length));
  await btn("Add photos").waitFor();                                 // the button says "sending" until then
  await page.evaluate(() => window.dispatchEvent(new Event("focus"))); // fetches the new sort now
  while (thumbs < total) await page.waitForTimeout(50);
  await page.waitForTimeout(300);
  await film(2.5, 1.05); mark("live upload");

  // ---- 3. name a face ------------------------------------------------------------------------------
  await demo("cap", "Name a face once, and it sticks.");
  await press(btn("People"), 0.45); await film(1.7, 1.1);
  const first = page.getByTitle("Click to name").first();
  await press(first, 0.45);
  const box = page.getByLabel("Name this person");
  for (const part of ["M", "Ma", "May", "Maya"]) { await box.fill(part); await film(0.08); }
  await box.press("Enter"); await film(0.8); mark("name a face");

  // ---- 4. the other sorts --------------------------------------------------------------------------
  await demo("cap", "By moment.");
  await press(btn("Time"), 0.35); await film(2.1, 1.1); mark("time");
  await demo("cap", "By color.");
  await press(btn("Color"), 0.3); await film(2.1, 1.1); mark("color");
  await demo("cap", "By who took them.");
  await press(btn("Who shot it"), 0.3); await film(2, 1.1); mark("who shot it");

  // ---- 5. search -----------------------------------------------------------------------------------
  await demo("cap", "Search in plain words.");
  await press(btn("Look"), 0.35); await film(1.5, 1.15);
  const find = page.getByPlaceholder("Find a photo…");
  await point(find, 0.35);
  for (const query of ["sunset", "pancakes"]) {
    for (let k = 1; k <= query.length; k++) { await find.fill(query.slice(0, k)); await film(0.067); }
    await settle(500); await film(1.6);
  }
  mark("search");

  // ---- 6. back to the pile it started from -----------------------------------------------------------
  const opening = `data:image/jpeg;base64,${fs.readFileSync(frame(0)).toString("base64")}`;
  await demo("cap", "Drop in your photos. They sort themselves.");
  await demo("still", opening);
  await film(0.45); mark("loop");

  console.log(JSON.stringify({ frames: f, seconds: f / FPS, photos: total, marks, errors: errors.slice(0, 5) }, null, 1));
  await browser.close();
})();
