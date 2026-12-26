// Finding faces (YuNet) and telling them apart (SFace). OpenCV wraps the same two models for the Python
// worker; here their inputs and outputs are handled by hand.

export const FIND = 640; // px, the square YuNet looks at
export const CROP = 112; // px, the square SFace looks at
const MIN_SCORE = 0.8, MAX_OVERLAP = 0.3;
// where the eyes, nose and mouth corners belong in SFace's crop
const TEMPLATE = [38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041];

export type Found = { box: [number, number, number, number]; score: number; points: number[] };

function overlap(a: Found["box"], b: Found["box"]): number {
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]), h = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a[2] * a[3] + b[2] * b[3] - w * h);
}

/** YuNet's raw outputs to faces, in pixels of its input. */
export function readFaces(out: Record<string, Float32Array>, side = FIND): Found[] {
  const all: Found[] = [];
  for (const stride of [8, 16, 32]) {
    const cols = side / stride, cls = out[`cls_${stride}`], obj = out[`obj_${stride}`], bbox = out[`bbox_${stride}`], kps = out[`kps_${stride}`];
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (score < MIN_SCORE) continue;
      const c = i % cols, r = Math.floor(i / cols);
      const w = Math.exp(bbox[i * 4 + 2]) * stride, h = Math.exp(bbox[i * 4 + 3]) * stride;
      all.push({
        box: [(c + bbox[i * 4]) * stride - w / 2, (r + bbox[i * 4 + 1]) * stride - h / 2, w, h], score,
        points: Array.from({ length: 10 }, (_, k) => (kps[i * 10 + k] + (k % 2 ? r : c)) * stride),
      });
    }
  }
  all.sort((a, b) => b.score - a.score);
  const keep: Found[] = [];
  for (const f of all) if (keep.every((k) => overlap(k.box, f.box) <= MAX_OVERLAP)) keep.push(f);
  return keep;
}

/** The turn, scale and shift that best puts a face's five points on the template: canvas setTransform(a, b, -b, a, e, f). */
export function alignFace(points: number[]): { a: number; b: number; e: number; f: number } {
  let sx = 0, sy = 0, tx = 0, ty = 0;
  for (let i = 0; i < 10; i += 2) { sx += points[i] / 5; sy += points[i + 1] / 5; tx += TEMPLATE[i] / 5; ty += TEMPLATE[i + 1] / 5; }
  let a = 0, b = 0, size = 0;
  for (let i = 0; i < 10; i += 2) {
    const x = points[i] - sx, y = points[i + 1] - sy, u = TEMPLATE[i] - tx, v = TEMPLATE[i + 1] - ty;
    a += x * u + y * v;
    b += x * v - y * u;
    size += x * x + y * y;
  }
  a /= size || 1;
  b /= size || 1;
  return { a, b, e: tx - a * sx + b * sy, f: ty - b * sx - a * sy };
}
