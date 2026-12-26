// Looks at one photo at a time, off the main thread: a CLIP vector, faces, colors, sharpness, and when it was
// taken. The photo itself never leaves the device; only the models are downloaded.
import exifr from "exifr/dist/lite.esm.mjs";
import * as ort from "onnxruntime-web/wasm";
import { dominantColors, signatureColor } from "./color.ts";
import { alignFace, CROP, FIND, readFaces } from "./faces.ts";
import type { Answer, Job } from "./messages.ts";
import { tokenizer } from "./tokens.ts";
import type { FaceIn } from "./types.ts";

const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
const LARGE = 1280, THUMB = 256, CLIP = 224; // px
const MIN_FACE = 32; // px in the large copy; smaller faces are strangers in the background
const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073], CLIP_STD = [0.26862954, 0.26130258, 0.27577711];

ort.env.wasm.numThreads = 1; // more need headers GitHub Pages can't send; the page starts several of these workers instead
ort.env.wasm.wasmPaths = { mjs: `${self.location.origin}${BASE}/models/ort.mjs` };

async function get(name: string): Promise<Response> {
  const res = await fetch(`${BASE}/models/${name}`);
  if (!res.ok) throw new Error(`${name}: ${res.status}`);
  return res;
}
// The runtime is 15 MB, 4 MB zipped. Not every host zips it on the way, so it's stored zipped.
const runtime = once(async () => {
  const zipped = await get("ort.wasm.gz");
  ort.env.wasm.wasmBinary = await new Response(zipped.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
});
const session = (name: string) => once(async () => {
  const [bytes] = await Promise.all([get(name).then((r) => r.arrayBuffer()), runtime()]);
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
});
const clip = session("clip-image.onnx"), text = session("clip-text.onnx"), finder = session("face-find.onnx"), teller = session("face-tell.onnx");
const tokens = once(async () => tokenizer(await (await get("clip-merges.txt")).text()));

/** Runs the first time it's called, and again only if that failed. */
function once<T>(make: () => Promise<T>): () => Promise<T> {
  let made: Promise<T> | null = null;
  return () => (made ??= make().catch((e) => { made = null; throw e; }));
}

function canvas(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  return ctx;
}

/** The photo scaled to cover a w x h rectangle, cropped in the middle. */
function cover(img: CanvasImageSource, iw: number, ih: number, w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = canvas(w, h), k = Math.max(w / iw, h / ih);
  ctx.drawImage(img, (w - iw * k) / 2, (h - ih * k) / 2, iw * k, ih * k);
  return ctx;
}

/** RGBA pixels to the channel-by-channel numbers a model reads. */
function planes(px: Uint8ClampedArray, order: number[], mean = [0, 0, 0], std = [1, 1, 1]): Float32Array {
  const n = px.length / 4, out = new Float32Array(n * 3);
  order.forEach((ch, c) => { for (let i = 0; i < n; i++) out[c * n + i] = (px[i * 4 + ch] - mean[c]) / std[c]; });
  return out;
}

function sharpness(px: Uint8ClampedArray, w: number, h: number): number {
  const g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
  let sum = 0, sq = 0, n = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, v = g[i - 1] + g[i + 1] + g[i - w] + g[i + w] - 4 * g[i];
      sum += v; sq += v * v; n++;
    }
  return n ? sq / n - (sum / n) ** 2 : 0;
}

async function faces(large: OffscreenCanvas): Promise<FaceIn[]> {
  const k = FIND / Math.max(large.width, large.height), small = canvas(FIND, FIND);
  small.drawImage(large, 0, 0, large.width * k, large.height * k);
  const find = await finder(); // both face models read colors as OpenCV stores them: this one blue first...
  const out = await find.run({ input: new ort.Tensor("float32", planes(small.getImageData(0, 0, FIND, FIND).data, [2, 1, 0]), [1, 3, FIND, FIND]) });
  const found = readFaces(Object.fromEntries(Object.entries(out).map(([name, t]) => [name, t.data as Float32Array])));
  const list: FaceIn[] = [];
  for (const f of found) {
    const box = f.box.map((v) => v / k) as FaceIn["box"];
    if (Math.min(box[2], box[3]) < MIN_FACE) continue;
    const { a, b, e, f: shift } = alignFace(f.points.map((v) => v / k)), crop = canvas(CROP, CROP);
    crop.setTransform(a, b, -b, a, e, shift);
    crop.drawImage(large, 0, 0);
    const tell = await teller(); // ...and this one red first
    const vec = Float32Array.from((await tell.run({ data: new ort.Tensor("float32", planes(crop.getImageData(0, 0, CROP, CROP).data, [0, 1, 2]), [1, 3, CROP, CROP]) })).fc1.data as Float32Array);
    const len = Math.hypot(...vec) || 1;
    list.push({ box, score: f.score, vec: vec.map((v) => v / len) });
  }
  return list;
}

const two = (n: number) => String(n).padStart(2, "0");
/** A time with no zone, as a camera writes it. */
const local = (d: Date) => `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}T${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;

const isHeic = (bytes: ArrayBuffer) => /^ftyp(hei|hev|mif1|msf1)/.test(latin1(bytes.slice(4, 12)));
const latin1 = (bytes: ArrayBuffer) => new TextDecoder("latin1").decode(bytes);

async function takenAt(file: File, bytes: ArrayBuffer): Promise<string> {
  try {
    const tags = await exifr.parse(bytes, { reviveValues: false }); // its "pick" option breaks in the lite build
    // it can't follow every HEIC, but the date is in there as plain text
    const plain = isHeic(bytes) && !tags?.DateTimeOriginal ? /\d{4}:\d\d:\d\d \d\d:\d\d:\d\d/.exec(latin1(bytes))?.[0] : undefined;
    for (const stamp of [tags?.DateTimeOriginal, tags?.ModifyDate, plain]) {
      const time = String(stamp).replace(/^(\d{4}):(\d\d):(\d\d) (\d\d:\d\d:\d\d).*$/, "$1-$2-$3T$4");
      if (time.length === 19 && !Number.isNaN(Date.parse(time))) return time;
    }
  } catch { /* no readable EXIF: the photo is still fine */ }
  return local(new Date(file.lastModified));
}

/** The decoded photo, upright. iPhone HEIC photos open only in Safari, so elsewhere a decoder is fetched the first time one shows up. */
async function open(bytes: ArrayBuffer, type: string): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(new Blob([bytes], { type }), { imageOrientation: "from-image" });
  } catch (err) {
    if (!isHeic(bytes)) throw err;
    const { default: libheif } = await import("libheif-js/libheif-wasm/libheif-bundle.mjs");
    const [img] = new (await libheif()).HeifDecoder().decode(bytes);
    if (!img) throw err;
    const w = img.get_width(), h = img.get_height(), data = new ImageData(w, h);
    try {
      await new Promise<void>((done, fail) => img.display(data, (ok) => (ok ? done() : fail(err))));
    } finally {
      img.free();
    }
    return createImageBitmap(data);
  }
}

async function look(file: File, uploader: string): Promise<Omit<Extract<Answer, { kind: "photo" }>, "job">> {
  const bytes = await file.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-1", bytes));
  const id = [...hash.slice(0, 6)].map((b) => b.toString(16).padStart(2, "0")).join("");
  const img = await open(bytes, file.type);
  const k = Math.min(1, LARGE / Math.max(img.width, img.height)), w = Math.max(1, Math.round(img.width * k)), h = Math.max(1, Math.round(img.height * k));
  const large = canvas(w, h);
  large.fillStyle = "#fff"; // see-through PNGs lie on white
  large.fillRect(0, 0, w, h);
  large.drawImage(img, 0, 0, w, h);
  img.close();

  const thumb = cover(large.canvas, w, h, THUMB, THUMB), swatch = canvas(64, 64);
  swatch.drawImage(large.canvas, 0, 0, 64, 64);
  const colors = dominantColors(swatch.getImageData(0, 0, 64, 64).data);
  const seen = planes(cover(large.canvas, w, h, CLIP, CLIP).getImageData(0, 0, CLIP, CLIP).data, [0, 1, 2], CLIP_MEAN.map((v) => v * 255), CLIP_STD.map((v) => v * 255));
  const vec = Float32Array.from((await (await clip()).run({ pixels: new ort.Tensor("float32", seen, [1, 3, CLIP, CLIP]) })).vec.data as Float32Array);
  const photo = {
    id, file: file.name, uploader, time: await takenAt(file, bytes), width: w, height: h, colors, signature: signatureColor(colors),
    sharpness: sharpness(large.getImageData(0, 0, w, h).data, w, h), faces: await faces(large.canvas), vec,
  };
  const [thumbFile, largeFile] = await Promise.all([
    thumb.canvas.convertToBlob({ type: "image/jpeg", quality: 0.88 }), large.canvas.convertToBlob({ type: "image/jpeg", quality: 0.86 }),
  ]);
  return { kind: "photo", photo, thumb: thumbFile, large: largeFile };
}

async function words(q: string): Promise<Float32Array> {
  const [model, read] = await Promise.all([text(), tokens()]);
  return Float32Array.from((await model.run({ tokens: new ort.Tensor("int64", read(q), [1, 77]) })).vec.data as Float32Array);
}

const say = (a: Answer) => self.postMessage(a);

// one at a time: two big photos decoded at once can be more memory than a phone gives a page
let line: Promise<void> = Promise.resolve();
self.onmessage = (e: MessageEvent<Job>) => {
  const m = e.data;
  line = line.then(async () => {
    let models = true;
    try {
      if (m.kind === "text") return say({ kind: "vector", job: m.job, vec: await words(m.text) });
      await Promise.all([clip(), finder(), teller()]);
      models = false; // from here on a failure is about this photo
      say({ ...(await look(m.file, m.uploader)), job: m.job });
    } catch (err) {
      say({ kind: "error", job: m.job, message: String(err), models });
    }
  });
};
