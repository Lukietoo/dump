// Photos grouped into moments by capture time, laid out as a contact sheet. Same as worker/dump_worker/timeline.py.
import type { XY } from "./types.ts";

const GAP = 45 * 60 * 1000; // a longer pause than this starts a new moment

/** Moment number per photo, in time order. */
export function moments(times: number[]): number[] {
  const order = times.map((_, i) => i).sort((a, b) => times[a] - times[b] || a - b);
  const out = new Array<number>(times.length).fill(0);
  let m = 0;
  order.forEach((i, k) => {
    if (k && times[i] - times[order[k - 1]] > GAP) m++;
    out[i] = m;
  });
  return out;
}

function bands(times: number[], ids: number[]): number[][] {
  const count = Math.max(...ids) + 1;
  return Array.from({ length: count }, (_, m) => ids.flatMap((id, i) => (id === m ? [i] : [])).sort((a, b) => times[a] - times[b] || a - b));
}

/** One band per moment, top to bottom, labels on the left. */
export function timeLayout(times: number[], ids: number[]): { pos: XY[]; cell: number } {
  if (!times.length) return { pos: [], cell: 1 };
  const rows = bands(times, ids);
  const longest = rows.length > 1 ? Math.max(...rows.map((b) => b.length)) : Math.ceil(Math.sqrt(2 * times.length)); // one moment: a block, not a thin strip
  const cols = Math.min(30, Math.max(6, longest));
  const pos = new Array<XY>(times.length);
  let y = 0;
  for (const b of rows) {
    b.forEach((i, k) => { pos[i] = [k % cols, -(y + Math.floor(k / cols))]; });
    y += Math.ceil(b.length / cols) + 0.9;
  }
  const right = Math.max(...pos.map((p) => p[0])), low = Math.min(...pos.map((p) => p[1])), high = Math.max(...pos.map((p) => p[1]));
  for (const p of pos) { p[0] -= right * 0.38; p[1] -= (low + high) / 2; } // shifted right: labels sit on the left
  const span = Math.max(...pos.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[1])))) || 1;
  return { pos: pos.map(([x, v]) => [(x / span) * 0.95, (v / span) * 0.95]), cell: 0.95 / span };
}

/** For a narrow screen: labels go above their band, and bands wrap at whatever width draws the photos biggest. */
export function tallTimeLayout(times: number[], ids: number[], aspect: number): { pos: XY[]; cell: number } {
  if (!times.length) return { pos: [], cell: 1 };
  const rows = bands(times, ids), label = 0.45 + 0.035 * Math.sqrt(times.length);
  let cols = 1, size = Infinity;
  for (let c = 1; c <= Math.max(...rows.map((b) => b.length)); c++) {
    const s = Math.max(c / aspect, rows.reduce((t, b) => t + Math.ceil(b.length / c), 0) + label * rows.length);
    if (s < size) { size = s; cols = c; }
  }
  const pos = new Array<XY>(times.length);
  let y = 0;
  for (const b of rows) {
    b.forEach((i, k) => { pos[i] = [k % cols, -(y + Math.floor(k / cols))]; });
    y += Math.ceil(b.length / cols) + label;
  }
  const xs = pos.map((p) => p[0]), ys = pos.map((p) => p[1]);
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
  const scale = 1 / (Math.max(Math.max(...xs) - cx, Math.max(...ys) - cy) + 0.5);
  return { pos: pos.map(([x, v]) => [(x - cx) * scale, (v - cy) * scale]), cell: scale };
}
