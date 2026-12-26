// The browser's sort against the Python worker's answers (golden.json) and against made-up dumps.
// Run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";
import golden from "./golden.json" with { type: "json" };
import { colorLayout, dominantColors, rgbToLab, signatureColor } from "../src/sorter/color.ts";
import { disc } from "../src/sorter/layout.ts";
import { assign, averageLink, random } from "../src/sorter/math.ts";
import { planMosaic } from "../src/sorter/mosaic.ts";
import { clusterPeople } from "../src/sorter/people.ts";
import { sortDump } from "../src/sorter/sort.ts";
import { moments, tallTimeLayout, timeLayout } from "../src/sorter/timeline.ts";
import type { PhotoIn } from "../src/sorter/types.ts";

type RGB = [number, number, number];
const close = (got: number[][], want: number[][], within = 1e-4) => {
  assert.equal(got.length, want.length);
  got.forEach((row, i) => row.forEach((v, j) => assert.ok(Math.abs(v - want[i][j]) <= within, `row ${i}: ${row} is not ${want[i]}`)));
};
const times = golden.times.map((t) => new Date(t).getTime());

test("moments and both time layouts match Python", () => {
  assert.deepEqual(moments(times), golden.moments);
  const wide = timeLayout(times, golden.moments), tall = tallTimeLayout(times, golden.moments, 0.62);
  close(wide.pos, golden.time.pos);
  close(tall.pos, golden.time_tall.pos);
  close(timeLayout(times, times.map(() => 0)).pos, golden.time_one.pos); // photos without dates
  assert.ok(Math.abs(wide.cell - golden.time.cell) < 1e-9 && Math.abs(tall.cell - golden.time_tall.cell) < 1e-9);
});

test("colors match Python", () => {
  const rgb = golden.rgb as RGB[];
  close(rgb.map((c) => rgbToLab(...c)), golden.lab, 1.01); // OpenCV rounds to whole numbers
  close(colorLayout(rgb).pos, golden.color.pos);
  close(colorLayout(rgb, 0.62).pos, golden.color_tall.pos);
  assert.deepEqual(golden.swatches.map((s) => signatureColor(s as never)), golden.signatures);
});

test("round blocks match Python", () => {
  for (const [n, cells] of Object.entries(golden.discs)) close(disc(+n), cells);
});

test("faces group into the same people as in Python", () => {
  const { labels, people } = clusterPeople(golden.faces.map((f) => Float32Array.from(f)));
  assert.deepEqual(labels, golden.people);
  assert.equal(people.length, golden.n_people);
});

test("average-link clustering agrees with doing it the slow way", () => {
  const rng = random(3);
  const vecs = Array.from({ length: 40 }, () => {
    const v = Array.from({ length: 6 }, () => rng() - 0.5), len = Math.hypot(...v);
    return v.map((x) => x / len);
  });
  const far = (a: number[], b: number[]) => a.reduce((s, i) => s + b.reduce((t, j) => t + 1 - vecs[i].reduce((u, x, k) => u + x * vecs[j][k], 0), 0), 0) / (a.length * b.length);
  const groups = vecs.map((_, i) => [i]);
  for (;;) {
    let best = [0, 0, Infinity];
    groups.forEach((a, i) => groups.forEach((b, j) => { if (j > i && far(a, b) < best[2]) best = [i, j, far(a, b)]; }));
    if (best[2] > 0.6) break;
    groups[best[0]].push(...groups.splice(best[1], 1)[0]);
  }
  const got = averageLink(vecs, 0.6);
  assert.equal(new Set(got).size, groups.length);
  for (const g of groups) assert.equal(new Set(g.map((i) => got[i])).size, 1);
});

test("assign finds the best total, not the best first pick", () => {
  assert.deepEqual(assign([[10, 9, 0], [9, 1, 0]]), [1, 0]);
  assert.deepEqual(assign([[-1000, -1000, 5]]), [2]);
  assert.deepEqual(assign([[1], [3], [2]]), [-1, 0, -1]); // more rows than columns
});

test("dominant colors of a two-color picture", () => {
  const px = new Uint8ClampedArray(64 * 64 * 4);
  for (let i = 0; i < 64 * 64; i++) px.set(i % 4 ? [200, 40, 40, 255] : [30, 60, 200, 255], i * 4);
  const c = dominantColors(px);
  assert.deepEqual(c.map((x) => x.share), [0.75, 0.25]);
  close([c[0].rgb, c[1].rgb], [[200, 40, 40], [30, 60, 200]], 2);
});

test("a mosaic uses tiles of the right color and never puts one next to itself", () => {
  const cols = 12, px = new Uint8ClampedArray(cols * 12 * 4);
  for (let i = 0; i < cols * 12; i++) px.set(i % cols < 6 ? [220, 30, 30, 255] : [30, 30, 220, 255], i * 4);
  const reds = Array.from({ length: 12 }, (_, i) => rgbToLab(215 - i, 30 + i, 30)), blues = Array.from({ length: 12 }, (_, i) => rgbToLab(30, 30 + i, 215 - i));
  const plan = planMosaic(px, cols, [...reds, ...blues]);
  plan.forEach((t, i) => {
    assert.equal(t < 12, i % cols < 6);
    if ((i + 1) % cols) assert.notEqual(t, plan[i + 1]);
  });
});

// ---- whole dumps ------------------------------------------------------------------------

const DIM = 64;
const unit = (v: number[]) => { const len = Math.hypot(...v); return Float32Array.from(v, (x) => x / len); };
const gauss = (rng: () => number) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
const vector = (rng: () => number, dim = DIM) => Array.from({ length: dim }, () => gauss(rng));

const PLACES = [0, 1, 2, 3].map((k) => vector(random(1000 + k)));

/** Three friends, four places, three moments per place's day; every photo's place is in its file name. */
function trip(n: number, seed = 1): PhotoIn[] {
  const rng = random(seed), places = PLACES, looks = [0, 1, 2].map(() => vector(rng)), faces = [0, 1, 2].map(() => vector(rng, 32));
  return Array.from({ length: n }, (_, i) => {
    const place = i % 4, who = Math.floor(i / 4) % 4; // 3: nobody in the photo
    const mix = places[place].map((v, j) => v + (who < 3 ? looks[who][j] * 1.2 : 0) + gauss(rng) * 0.4);
    return {
      id: `p${String(i).padStart(4, "0")}`, file: `place${place}.jpg`, uploader: "you", width: 1280, height: 960,
      time: `2026-07-1${place + 1}T1${i % 3}:${String(Math.floor(i / 12) % 40).padStart(2, "0")}:00`,
      colors: [{ hex: "#c83c28", rgb: [Math.floor(rng() * 255), 60, 40], share: 1 }], signature: [200, 60, 40], sharpness: 50 + rng() * 100,
      faces: who < 3 ? [{ box: [100, 100, 80, 80], score: 0.9, vec: unit(faces[who].map((v) => v + gauss(rng) * 0.3)) }] : [],
      vec: unit(mix),
    };
  });
}
// three words for each place, as a big place is split into groups that need their own names
const tags = PLACES.flatMap((p, k) => [1, 2, 3].map((v) => ({
  name: `place ${k}, word ${v}`, vec: unit(p.map((x, j) => x + gauss(random(k * 1e4 + v * 1e3 + j)) * 0.3)), nameable: true,
})));

for (const n of [0, 1, 2, 3, 7, 8, 30, 120, 300])
  test(`a dump of ${n}: every view places every photo, and nothing overlaps`, () => {
    const { layout } = sortDump(trip(n), tags);
    assert.equal(layout.photos.length, n);
    for (const [pos, cells] of [["pos", layout.cells], ["pos_tall", layout.cells_tall!]] as const)
      for (const view of Object.keys(cells) as (keyof typeof cells)[]) {
        const at = layout.photos.map((p) => p[pos]![view]);
        for (const [x, y] of at) assert.ok(Math.abs(x) <= 1.0001 && Math.abs(y) <= 1.0001, `${view} leaves the stage: ${x}, ${y}`);
        for (let i = 0; i < n; i++)
          for (let j = i + 1; j < n; j++)
            assert.ok(Math.max(Math.abs(at[i][0] - at[j][0]), Math.abs(at[i][1] - at[j][1])) > cells[view] * 0.98, `${pos} ${view}: ${i} and ${j} overlap`);
      }
    JSON.stringify(layout, (_, v) => { assert.ok(typeof v !== "number" || Number.isFinite(v), "not a number"); return v; });
  });

test("Look groups by place, People by person, whatever order the photos come in", () => {
  const photos = trip(120), { layout } = sortDump(photos, tags);
  const places = layout.regions.filter((r) => r.name?.startsWith("place"));
  assert.equal(new Set(places.map((r) => r.name![6])).size, 4);
  assert.ok(places.reduce((n, r) => n + r.count, 0) > 90, "most photos are in a named group");
  for (const r of places) assert.equal(new Set(layout.photos.filter((p) => p.region === r.id).map((p) => p.file)).size, 1, r.name!);
  assert.equal(layout.people.length, 3);
  assert.deepEqual(layout.people.map((p) => p.count), [32, 32, 28]);
  assert.deepEqual(sortDump([...photos].reverse(), tags).layout, layout);
});

test("a small set finds its own number of places, with or without words for them", () => {
  const rng = random(5), centers = Array.from({ length: 8 }, () => vector(rng));
  for (const [places, each] of [[8, 3], [2, 12], [5, 5]]) {
    const photos = trip(places * each).map((p, i) => ({
      ...p, file: `${i % places}`, faces: [], time: "2026-07-11T12:00:00", colors: [{ hex: "#808080", rgb: [128, 128, 128] as [number, number, number], share: 1 }], vec: unit(centers[i % places].map((v) => v + gauss(rng) * 0.3)),
    }));
    const { layout } = sortDump(photos, []); // no words at all, so no group gets a name
    assert.equal(layout.regions.length, places);
    for (const r of layout.regions) {
      assert.equal(r.name, null);
      assert.equal(new Set(layout.photos.filter((p) => p.region === r.id).map((p) => p.file)).size, 1);
    }
  }
});

test("photos that lost their dates are still grouped by place, not by who is in them", () => {
  const { layout } = sortDump(trip(120).map((p) => ({ ...p, time: "2026-07-11T12:00:00" })), tags);
  assert.equal(layout.moments.length, 1);
  assert.ok(layout.regions.length >= 4);
  for (const r of layout.regions) assert.equal(new Set(layout.photos.filter((p) => p.region === r.id).map((p) => p.file)).size, 1);
});
