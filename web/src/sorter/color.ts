// Dominant colors (k-means in LAB) and the color-sorted grid. Same as worker/dump_worker/color.py.
import { kmeans } from "./math.ts";
import type { Swatch, XY } from "./types.ts";

type RGB = [number, number, number];
const lin = (c: number) => ((c /= 255) > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92);
const gam = (c: number) => 255 * (c > 0.0031308 ? 1.055 * c ** (1 / 2.4) - 0.055 : 12.92 * c);
const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
const finv = (t: number) => (t > 0.206893 ? t ** 3 : (t - 16 / 116) / 7.787);

/** sRGB bytes to LAB on OpenCV's 0..255 scale, so the numbers mean the same as in the Python worker. */
export function rgbToLab(r: number, g: number, b: number): RGB {
  r = lin(r); g = lin(g); b = lin(b);
  const x = f((0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.950456);
  const Y = 0.212671 * r + 0.71516 * g + 0.072169 * b, y = f(Y);
  const z = f((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754);
  const L = Y > 0.008856 ? 116 * y - 16 : 903.3 * Y;
  return [(L * 255) / 100, 500 * (x - y) + 128, 200 * (y - z) + 128];
}

export function labToRgb(L: number, A: number, B: number): RGB {
  const y = ((L * 100) / 255 + 16) / 116, x = y + (A - 128) / 500, z = y - (B - 128) / 200;
  const X = finv(x) * 0.950456, Y = finv(y), Z = finv(z) * 1.088754;
  const c = (v: number) => Math.round(Math.min(255, Math.max(0, gam(v))));
  return [c(3.240479 * X - 1.53715 * Y - 0.498535 * Z), c(-0.969256 * X + 1.875991 * Y + 0.041556 * Z), c(0.055648 * X - 0.204043 * Y + 1.057311 * Z)];
}

export const hex = ([r, g, b]: ArrayLike<number> & Iterable<number>) => "#" + [r, g, b].map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");

/** RGBA pixels to a list of LAB rows. */
export function labPixels(px: Uint8ClampedArray): RGB[] {
  const out: RGB[] = [];
  for (let i = 0; i < px.length; i += 4) out.push(rgbToLab(px[i], px[i + 1], px[i + 2]));
  return out;
}

/** Top-k colors of a small RGBA image by share. Clustering in LAB, so "close" means close to the eye. */
export function dominantColors(px: Uint8ClampedArray, k = 5): Swatch[] {
  const lab = labPixels(px);
  const kinds = new Set(lab.map((c) => c.map(Math.round).join())).size;
  const { labels, centers } = kmeans(lab, Math.min(k, kinds), { restarts: 3, iters: 20 });
  const share = new Array<number>(centers.length).fill(0);
  for (const l of labels) share[l] += 1 / labels.length;
  return centers
    .map((c, i) => {
      const rgb = labToRgb(c[0], c[1], c[2]);
      return { hex: hex(rgb), rgb, share: Math.round(share[i] * 1e4) / 1e4 };
    })
    .sort((a, b) => b.share - a.share);
}

export function rgbToHsv([r, g, b]: RGB): RGB {
  const max = Math.max(r, g, b) / 255, min = Math.min(r, g, b) / 255, d = max - min;
  if (!d) return [0, 0, max];
  const [R, G, B] = [r / 255, g / 255, b / 255];
  const h = max === R ? (G - B) / d : max === G ? (B - R) / d + 2 : (R - G) / d + 4;
  return [(h / 6 + 1) % 1, d / max, max];
}

/** The color a photo "reads as": the most saturated of its big colors, so grey skies don't win. */
export function signatureColor(colors: Swatch[]): RGB {
  let best = colors[0].rgb, top = -1;
  for (const c of colors) {
    const [, s, v] = rgbToHsv(c.rgb), score = c.share * (0.25 + s) * (0.3 + v);
    if (score > top) { best = c.rgb; top = score; }
  }
  return best;
}

/** A sorted swatch grid: hue in reading order, greys at the end. `aspect` is the grid's width / height. */
export function colorLayout(signatures: RGB[], aspect = 1.6): { pos: XY[]; cell: number } {
  const n = signatures.length;
  if (!n) return { pos: [], cell: 1 };
  const keys = signatures.map((c) => {
    const [h, s, v] = rgbToHsv(c), grey = s < 0.18 || v < 0.15;
    return [grey ? 1 : 0, grey ? v : (h + 0.08) % 1, -v]; // the seam of the hue circle sits in magenta, a rare photo color
  });
  const order = keys.map((_, i) => i).sort((a, b) => keys[a][0] - keys[b][0] || keys[a][1] - keys[b][1] || keys[a][2] - keys[b][2] || a - b);
  const cols = Math.ceil(Math.sqrt(n * aspect));
  const pos = new Array<XY>(n);
  order.forEach((i, rank) => { pos[i] = [rank % cols, -Math.floor(rank / cols)]; });
  const w = Math.min(cols, n) - 1, h = Math.ceil(n / cols) - 1;
  const span = Math.max(w, h) / 2 || 1;
  return { pos: pos.map(([x, y]) => [((x - w / 2) / span) * 0.95, ((y + h / 2) / span) * 0.95]), cell: 0.95 / span };
}
