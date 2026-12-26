// Where every photo goes. Same rules as worker/dump_worker/layout.py; everything is in roughly [-1, 1].
import { dist2, dot, kmeans, mean, median, random } from "./math.ts";
import type { Placed, XY } from "./types.ts";

// width / height a layout aims to fill: every view is laid out once for each, the page picks one
export const WIDE = 1.45; // a laptop window minus the panel
export const TALL = 0.62; // a phone held upright

/** Photos with nearly the same CLIP vector are one group (union-find). Returns a group id per photo. */
export function duplicateGroups(vecs: Float32Array[], threshold: number): number[] {
  const parent = vecs.map((_, i) => i);
  const find = (a: number): number => (parent[a] === a ? a : (parent[a] = find(parent[a])));
  for (let i = 0; i < vecs.length; i++)
    for (let j = i + 1; j < vecs.length; j++) if (dot(vecs[i], vecs[j]) >= threshold) parent[find(j)] = find(i);
  const ids = new Map<number, number>();
  return parent.map((_, i) => {
    const r = find(i);
    if (!ids.has(r)) ids.set(r, ids.size);
    return ids.get(r)!;
  });
}

const SMALL_SET = 72; // photos below which the number of groups is read off the photos instead of a rule

/** 24 photos can be 2 places or 10, so no fixed rule fits: try each number of groups and keep the one whose
 *  photos sit closest to their own group compared with the next one over (the silhouette score). */
function clearestSplit(rows: Float64Array[]): number[] {
  const far = rows.map((a) => Float64Array.from(rows, (b) => Math.sqrt(dist2(a, b))));
  let best: number[] = [], bestScore = -Infinity;
  for (let k = 2; k <= Math.min(14, rows.length >> 1); k++) {
    const { labels } = kmeans(rows, k), size = new Array<number>(k).fill(0);
    for (const l of labels) size[l]++;
    let score = 0;
    labels.forEach((own, i) => {
      if (size[own] < 2) return; // alone in its group: neither close nor far
      const total = new Float64Array(k);
      labels.forEach((l, j) => { total[l] += far[i][j]; });
      const inside = total[own] / (size[own] - 1);
      const next = Math.min(...[...total].flatMap((t, l) => (l !== own && size[l] ? [t / size[l]] : [])));
      if (Number.isFinite(next)) score += (next - inside) / (Math.max(inside, next) || 1);
    });
    if (score > bestScore) { best = labels; bestScore = score; }
  }
  return best;
}

/** Group photos into places for the Look view. Fewer than 8 photos stay one group (-1). */
export function regionClusters(rows: Float64Array[]): number[] {
  const n = rows.length;
  if (n < 8) return new Array(n).fill(-1);
  if (n < SMALL_SET) return clearestSplit(rows);
  const k = Math.min(12, Math.max(2, Math.round(Math.sqrt(n / 2))));
  const { labels } = kmeans(rows, k, { restarts: 20 });
  // a fixed k tends to merge two real places into one oversized group: split any that is twice the usual size
  const members = (r: number) => labels.flatMap((l, i) => (l === r ? [i] : []));
  const usual = median(Array.from({ length: k }, (_, r) => members(r).length));
  let next = k;
  for (let r = 0; r < k; r++) {
    const idx = members(r);
    if (idx.length < 16 || idx.length <= 2 * usual) continue;
    const half = kmeans(idx.map((i) => rows[i]), 2);
    idx.forEach((i, j) => { if (half.labels[j]) labels[i] = next; });
    next++;
  }
  return labels;
}

/** A spot per group so that groups that look alike start near each other: the two main directions of their centers. */
export function groupMap(rows: Float64Array[], ids: number[]): Map<number, XY> {
  const keys = [...new Set(ids)];
  const centers = keys.map((k) => mean(rows.filter((_, i) => ids[i] === k)));
  const mid = mean(centers);
  const c = centers.map((v) => v.map((x, j) => x - mid[j]));
  const gram = c.map((a) => c.map((b) => dot(a, b)));
  const axes: number[][] = [];
  const rng = random(1);
  for (let a = 0; a < 2; a++) {
    let v = keys.map(() => rng() - 0.5), size = 0;
    for (let it = 0; it < 200; it++) { // power iteration
      const w = gram.map((row) => dot(row, v));
      for (const u of axes) { const p = dot(w, u) / (dot(u, u) || 1); w.forEach((_, i) => (w[i] -= p * u[i])); }
      size = Math.sqrt(dot(w, w));
      if (size < 1e-12) break;
      v = w.map((x) => x / size);
    }
    axes.push(v.map((x) => x * Math.sqrt(size)));
  }
  return new Map(keys.map((k, i) => [k, [axes[0][i], axes[1][i]]]));
}

/** n cells of a square grid that together look round, nearest the middle first. */
export function disc(n: number): XY[] {
  const side = Math.ceil(Math.sqrt(n)) + 3;
  let best: { r: number; cells: XY[] } | null = null;
  for (const [ox, oy] of [[0, 0], [0.5, 0.5], [0.5, 0]]) { // center on a cell, a corner or an edge: take the rounder one
    const cells: { p: XY; r: number; a: number }[] = [];
    for (let y = -side; y <= side; y++)
      for (let x = -side; x <= side; x++) {
        const p: XY = [x + ox, y + oy];
        cells.push({ p, r: Math.round(Math.hypot(...p) * 1e6), a: Math.round(Math.atan2(p[0], p[1]) * 1e6) });
      }
    cells.sort((a, b) => a.r - b.r || a.a - b.a);
    const r = cells[n - 1].r;
    if (!best || r < best.r) best = { r, cells: cells.slice(0, n).map((c) => c.p) };
  }
  const xs = best!.cells.map((c) => c[0]), ys = best!.cells.map((c) => c[1]);
  const mx = (Math.max(...xs) + Math.min(...xs)) / 2, my = (Math.max(...ys) + Math.min(...ys)) / 2;
  return best!.cells.map(([x, y]) => [x - mx, y - my]);
}

/**
 * Separate islands, one per group: each a round block of its photos, best shot in the middle.
 *
 * Islands start in the direction of their anchor, are pulled together and pushed apart until none touch,
 * with clear space above each one for its label.
 */
export function islands(ids: number[], anchor: Map<number, XY>, scores: number[], aspect = WIDE): Placed {
  const n = ids.length;
  if (!n) return { pos: [], tops: new Map(), cell: 1 };
  const keys = [...new Set(ids)].sort((a, b) => a - b);
  const members = keys.map((k) => ids.flatMap((id, i) => (id === k ? [i] : [])).sort((a, b) => scores[b] - scores[a] || a - b));
  const blocks = members.map((m) => disc(m.length)); // in cells
  // labels keep their size on screen while cells shrink as a dump grows, so in cells they get bigger
  const labelH = 0.7 + 0.09 * Math.sqrt(n), labelW = 0.3 * Math.sqrt(n);
  const radius = blocks.map((b) => Math.max(Math.max(...b.map((c) => Math.hypot(...c))) + 0.7, labelW / 2) + labelH / 2 + 0.15);

  const separate = (c: XY[], rounds: number) => {
    for (let it = 0; it < rounds; it++) {
      const push: XY[] = c.map(() => [0, 0]);
      let worst = 0;
      for (let a = 0; a < c.length; a++)
        for (let b = a + 1; b < c.length; b++) {
          const dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1], d = Math.hypot(dx, dy) || 1e-9;
          const over = radius[a] + radius[b] - d;
          if (over <= 0) continue;
          worst = Math.max(worst, over);
          push[a][0] += (dx / d) * over; push[a][1] += (dy / d) * over;
          push[b][0] -= (dx / d) * over; push[b][1] -= (dy / d) * over;
        }
      if (worst < 1e-3) break;
      c.forEach((p, i) => { p[0] += push[i][0] * 0.35; p[1] += push[i][1] * 0.35; });
    }
  };

  const total = radius.reduce((a, b) => a + b, 0), rng = random(0);
  const spots = keys.map((k) => anchor.get(k) ?? [0, 0]);
  const mx = spots.reduce((s, p) => s + p[0], 0) / keys.length, my = spots.reduce((s, p) => s + p[1], 0) / keys.length;
  const start = spots.map(([x, y]): XY => [(x - mx) * total + (rng() - 0.5) * 1e-3, (y - my) * total + (rng() - 0.5) * 1e-3]);
  let centers = start, size = Infinity;
  for (let turn = 0; turn < (keys.length > 1 ? 8 : 1); turn++) { // which way up is arbitrary: keep the turn that fits best
    const cos = Math.cos((turn * Math.PI) / 8), sin = Math.sin((turn * Math.PI) / 8);
    const c = start.map(([x, y]): XY => [x * cos - y * sin, x * sin + y * cos]);
    for (let it = 0; it < 250; it++) {
      c.forEach((p) => { p[0] *= 1 - 0.05 / aspect; p[1] *= 1 - 0.05 * aspect; });
      separate(c, 3);
    }
    separate(c, 3000);
    const w = Math.max(...c.map((p, i) => p[0] + radius[i])) - Math.min(...c.map((p, i) => p[0] - radius[i]));
    const h = Math.max(...c.map((p, i) => p[1] + radius[i])) - Math.min(...c.map((p, i) => p[1] - radius[i]));
    if (Math.max(w / aspect, h) < size - 1e-6) { size = Math.max(w / aspect, h); centers = c; }
  }

  const raw = new Array<XY>(n);
  members.forEach((m, k) => m.forEach((i, j) => { // the label takes the top of the island's circle
    raw[i] = [blocks[k][j][0] + centers[k][0], blocks[k][j][1] + centers[k][1] - labelH / 2];
  }));
  const xs = raw.map((p) => p[0]), ys = raw.map((p) => p[1]);
  const lo = [Math.min(...xs) - 0.5, Math.min(...ys) - 0.5], hi = [Math.max(...xs) + 0.5, Math.max(...ys) + 0.5];
  const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2, scale = 2 / Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  const fit = ([x, y]: XY): XY => [(x - cx) * scale, (y - cy) * scale];
  return {
    pos: raw.map(fit),
    tops: new Map(keys.map((k, j) => [k, fit([centers[j][0], Math.max(...members[j].map((i) => raw[i][1])) + 0.5])])),
    cell: scale,
  };
}

/** One island per label (people, uploaders), with neighbours in `order` placed next to each other. */
export function ring(ids: number[], order: number[], scores: number[], aspect = WIDE): Placed {
  const present = order.filter((k) => ids.includes(k));
  const spot = new Map(present.map((k, j): [number, XY] => {
    const a = (2 * Math.PI * j) / present.length + Math.PI / 2;
    return [k, present.length > 1 ? [-Math.cos(a), Math.sin(a)] : [0, 0]];
  }));
  return islands(ids, spot, scores, aspect);
}
