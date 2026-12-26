// A dump that lives in this browser tab: the visitor's own photos, read and sorted on their device.
// Answers the same calls as the worker's API (api.ts), so the page doesn't know the difference.
import { labPixels, hex } from "@/sorter/color.ts";
import type { Tag } from "@/sorter/labels.ts";
import { dot } from "@/sorter/math.ts";
import type { Answer, Job } from "@/sorter/messages.ts";
import { planMosaic } from "@/sorter/mosaic.ts";
import type { PhotoIn } from "@/sorter/types.ts";
import type { Layout, MosaicPlan, Status } from "./api";

export const MINE = "mine"; // this dump's id
export const MAX_PHOTOS = 500;
const MODELS = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/models`;
const SORT_AT = [16, 48, 120, 280]; // photos read before each early sort, so nobody waits for the last one to see something
const SAME_PERSON = 0.5; // how close a face must be to a named one to take its name
// cut-offs for the small CLIP model; how they were picked: docs/notes.md
const MIN_BEST = 0.38, WITHIN = 0.06;

type Read = { photo: PhotoIn; file: File; thumb: string; large: string; tile: [number, number, number] };

const photos = new Map<string, Read>();
let layout: Layout | null = null;
let people: ArrayLike<number>[] = []; // each current person's mean face
let named: { name: string; face: ArrayLike<number> }[] = [];
let version = 0, total = 0, seen = 0, failed: string | null = null, busy = false;
const unread: string[] = [];

export const thumbOf = (id: string) => photos.get(id)?.thumb ?? "";
export const largeOf = (id: string) => photos.get(id)?.large ?? "";
export const fileOf = (id: string) => photos.get(id)?.file;

// ---- the workers that look at photos ----------------------------------------------------

const waiting = new Map<number, (a: Answer) => void>();
let workers: Worker[] = [], jobs = 0;

function hire(): Worker {
  const w = new Worker(new URL("../sorter/look.worker.ts", import.meta.url), { type: "module" });
  w.onmessage = (e: MessageEvent<Answer>) => {
    waiting.get(e.data.job)?.(e.data);
    waiting.delete(e.data.job);
  };
  w.onerror = (e) => { // the worker itself broke: fail whatever is waiting instead of hanging
    e.preventDefault();
    for (const [job, done] of waiting) done({ kind: "error", job, message: e.message || "the photo reader stopped", models: true });
    waiting.clear();
    workers.forEach((x) => x.terminate());
    workers = [];
  };
  workers.push(w);
  return w;
}

const ask = (w: Worker, job: Job extends infer J ? (J extends Job ? Omit<J, "job"> : never) : never) =>
  new Promise<Answer>((done) => {
    waiting.set(++jobs, done);
    w.postMessage({ ...job, job: jobs });
  });

/** How many photos to look at side by side: each worker holds its own copy of the models, and phones are short on memory. */
function crew(): number {
  const cores = navigator.hardwareConcurrency || 2;
  return matchMedia("(pointer: coarse)").matches ? Math.min(2, cores) : Math.max(1, Math.min(4, cores - 1));
}

// ---- adding photos ----------------------------------------------------------------------

/** Read and sort these files along with what's already here. Resolves when everything is in place. */
export async function addPhotos(files: File[], uploader = "you"): Promise<void> {
  const queue = files.filter((f) => !f.type || f.type.startsWith("image/")).slice(0, Math.max(0, MAX_PHOTOS - photos.size));
  if (!queue.length) return;
  failed = null;
  busy = true;
  total += queue.length;
  let early: Promise<void> | null = null, next = SORT_AT.find((n) => n > photos.size) ?? Infinity;
  const work = async (w: Worker, most = Infinity) => {
    for (let k = 0; k < most && queue.length && !failed; k++) {
      const f = queue.shift()!;
      const a = await ask(w, { kind: "look", file: f, uploader });
      if (a.kind === "photo") await keep(f, a);
      else if (a.kind === "error" && a.models) { failed = a.message; break; }
      else unread.push(f.name);
      seen++;
      version++;
      if (photos.size >= next && !early) {
        next = SORT_AT.find((n) => n > photos.size) ?? Infinity;
        early = sort().finally(() => { early = null; version++; });
      }
    }
  };
  await work(workers[0] ?? hire(), 1); // one photo alone first: the other workers then find the models already downloaded
  if (!failed) {
    while (workers.length < Math.min(crew(), queue.length)) hire();
    await Promise.all(workers.map((w) => work(w)));
  }
  await early; // or its older answer could land on top of the last one
  if (photos.size) await sort();
  total = seen = 0;
  busy = false;
  version++;
}

async function keep(file: File, { photo, thumb, large }: Extract<Answer, { kind: "photo" }>): Promise<void> {
  if (photos.has(photo.id)) return; // the same file twice
  const px = labPixels(await pixels(thumb, 16, 16));
  const tile = [0, 1, 2].map((j) => px.reduce((s, p) => s + p[j], 0) / px.length) as Read["tile"];
  photos.set(photo.id, { photo, file, thumb: URL.createObjectURL(thumb), large: URL.createObjectURL(large), tile });
}

let tags: Promise<Tag[]> | null = null;
async function loadTags(): Promise<Tag[]> {
  const res = await fetch(`${MODELS}/tags.json`);
  if (!res.ok) throw new Error(`tags.json: ${res.status}`);
  const { names, people: about, dim, vecs } = (await res.json()) as { names: string[]; people: string[]; dim: number; vecs: string };
  const bytes = Int8Array.from(atob(vecs), (c) => c.charCodeAt(0));
  return names.map((name, i) => {
    const v = Float32Array.from(bytes.subarray(i * dim, (i + 1) * dim)), len = Math.hypot(...v);
    return { name, vec: v.map((x) => x / len), nameable: !about.includes(name) };
  });
}

async function sort(): Promise<void> {
  const list = await (tags ??= loadTags()).catch((e) => { tags = null; failed = String(e); return null; });
  if (!list) return;
  const w = new Worker(new URL("../sorter/sort.worker.ts", import.meta.url), { type: "module" });
  const out = await new Promise<{ layout: Layout; faces: Float64Array[] } | { error: string }>((done) => {
    w.onmessage = (e) => done(e.data);
    w.onerror = (e) => done({ error: e.message || "the sort stopped" });
    w.postMessage({ photos: [...photos.values()].map((p) => p.photo), tags: list, unreadable: unread.length });
  });
  w.terminate();
  if ("error" in out) { failed = out.error; return; }
  layout = out.layout;
  people = out.faces;
  applyNames();
}

/** Person numbers change between sorts, faces don't: a name goes to whoever has the face it was given to. */
function applyNames(): void {
  if (!layout) return;
  for (const p of layout.people) { p.name = `Person ${p.id + 1}`; p.named = false; }
  for (const { name, face } of named) {
    const sims = people.map((f) => dot(f, face)), best = sims.indexOf(Math.max(...sims));
    if (best >= 0 && sims[best] >= SAME_PERSON) Object.assign(layout.people[best], { name, named: true });
  }
  layout = { ...layout };
}

/** What shows while the first photos are read: a pile that grows. */
function pile(): Layout {
  const spot = { similarity: [0, 0], people: [0, 0], time: [0, 0], color: [0, 0], uploader: [0, 0] } as Layout["photos"][number]["pos"];
  const cells = { similarity: 1, people: 1, time: 1, color: 1, uploader: 1 };
  return {
    version: 4, waiting: true, cells, people: [], regions: [], uploaders: [], moments: [], stats: { unreadable: unread.length },
    photos: [...photos.values()].map(({ photo: p }) => ({
      ...p, person: -1, moment: 0, region: -1, score: 0, dup_group: 0, is_best: true, faces: [], pos: spot,
    })),
  };
}

// ---- pictures ---------------------------------------------------------------------------

async function pixels(img: Blob, w: number, h: number): Promise<Uint8ClampedArray> {
  const bitmap = await createImageBitmap(img), canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  return ctx.getImageData(0, 0, w, h).data;
}

// ---- the calls the page makes -----------------------------------------------------------

export const localApi = {
  status: async (): Promise<Status> => ({ photos: total || photos.size, sorted: total ? seen : photos.size, processing: busy, version, error: failed }),
  layout: async (): Promise<Layout> => layout ?? pile(),
  mosaic: async (_dump: string, target: string, cols = 40): Promise<MosaicPlan> => {
    const others = [...photos].filter(([id]) => id !== target), pic = photos.get(target)!;
    const px = await pixels(await (await fetch(pic.thumb)).blob(), cols, cols);
    const plan = planMosaic(px, cols, others.map(([, p]) => p.tile));
    return {
      target, rows: cols, cols, cells: plan.map((i) => others[i][0]),
      colors: Array.from({ length: cols * cols }, (_, i) => hex([px[i * 4], px[i * 4 + 1], px[i * 4 + 2]])),
    };
  },
  search: async (_dump: string, q: string): Promise<{ id: string }[]> => {
    const a = await ask(workers[0] ?? hire(), { kind: "text", text: `a photo of ${q}` });
    if (a.kind !== "vector") throw new Error("search failed");
    const hits = [...photos].map(([id, p]) => ({ id, score: dot(p.photo.vec, a.vec) })).sort((x, y) => y.score - x.score);
    return hits.length && hits[0].score >= MIN_BEST ? hits.filter((h) => h.score >= hits[0].score - WITHIN) : [];
  },
  namePerson: async (_dump: string, person: number, name: string): Promise<{ name: string }> => {
    const face = people[person];
    if (face) {
      named = named.filter((n) => dot(n.face, face) < SAME_PERSON);
      if (name) named.push({ name, face });
      applyNames();
      version++;
    }
    return { name };
  },
};

/** File names that couldn't be opened, so the page can say why. */
export const unreadFiles = () => unread;
