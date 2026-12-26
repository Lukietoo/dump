// Rebuild one photo out of the others' thumbnails. Same rules as worker/dump_worker/mosaic.py.
import { labPixels } from "./color.ts";
import { random } from "./math.ts";

const CHROMA = 1.8; // a wrong hue (teal cheeks) looks worse than a wrong brightness
const REUSE = 10; // what a tile costs once it's been used as often as an even split would use it
const NEXT_TO_ITSELF = 30;

/** Which tile goes in each cell, row by row. `target` is the picture as cols x rows RGBA pixels. */
export function planMosaic(target: Uint8ClampedArray, cols: number, tiles: [number, number, number][]): number[] {
  const cells = labPixels(target), rows = cells.length / cols, even = Math.max(1, cells.length / tiles.length);
  const uses = new Array<number>(tiles.length).fill(0), plan = new Array<number>(cells.length).fill(-1);
  const order = cells.map((_, i) => i), rng = random(0);
  for (let i = order.length - 1; i > 0; i--) { // random order, so the price of reuse doesn't sweep top to bottom
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (const c of order) {
    const x = c % cols, y = (c - x) / cols, near = new Set<number>();
    for (let v = Math.max(0, y - 1); v <= Math.min(rows - 1, y + 1); v++)
      for (let u = Math.max(0, x - 1); u <= Math.min(cols - 1, x + 1); u++) near.add(plan[v * cols + u]);
    let best = 0, cost = Infinity;
    for (let t = 0; t < tiles.length; t++) {
      const d = Math.hypot(tiles[t][0] - cells[c][0], (tiles[t][1] - cells[c][1]) * CHROMA, (tiles[t][2] - cells[c][2]) * CHROMA);
      const total = d + (REUSE * uses[t]) / even + (near.has(t) ? NEXT_TO_ITSELF : 0);
      if (total < cost) { cost = total; best = t; }
    }
    plan[c] = best;
    uses[best]++;
  }
  return plan;
}
