// Client for the FastAPI worker (worker/dump_worker/api.py). The hosted demo swaps in saved files, see demo.ts.
import { DEMO, demoApi, FILES } from "./demo";
import { largeOf, localApi, MINE, thumbOf } from "./local";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export const VIEWS = ["similarity", "people", "time", "color", "uploader"] as const;
export type View = (typeof VIEWS)[number];

export type Photo = {
  id: string;
  file: string;
  uploader: string;
  time: string;
  colors: { hex: string; rgb: number[]; share: number }[];
  signature: number[];
  person: number;
  moment: number;
  region: number;
  score: number;
  width: number;
  height: number;
  dup_group: number;
  is_best: boolean;
  faces: { box: number[]; score: number; person: number }[];
  pos: Record<View, [number, number]>;
  pos_tall?: Record<View, [number, number]>; // the same views arranged for a phone; missing on dumps sorted before it existed
};

export type Layout = {
  version: number;
  waiting?: boolean; // nothing is sorted yet: show the photos so far as a pile
  cells: Record<View, number>;
  cells_tall?: Record<View, number>;
  photos: Photo[];
  people: { id: number; name: string; named?: boolean; cover_photo: string; cover_box: number[]; count: number; center: [number, number] | null }[];
  uploaders: { name: string; center: [number, number]; count: number }[];
  regions: { id: number; name: string | null; count: number; center: [number, number]; center_tall?: [number, number] }[];
  moments: { id: number; start: string; end: string; count: number; name: string | null; center: [number, number]; center_tall?: [number, number] }[];
  stats: Record<string, number>;
};

export type Status = { photos: number; sorted: number; processing: boolean; version: number; error: string | null };
export type MosaicPlan = { target: string; rows: number; cols: number; cells: string[]; colors: string[] };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json() as Promise<T>;
}

const photos = (dump: string) => (DEMO ? FILES : `${API}/dumps/${dump}`);
export const largeUrl = (dump: string, id: string) => dump === MINE ? largeOf(id) : `${photos(dump)}/large/${id}.jpg`;
export const thumbUrl = (dump: string, id: string) => dump === MINE ? thumbOf(id) : `${photos(dump)}/thumbs/${id}.jpg`;

export const carouselUrl = (dump: string, ids: string[]) => `${API}/dumps/${dump}/carousel.zip?ids=${ids.join(",")}`;

/** Local wall-clock ISO time, the same form the worker reads from EXIF. */
const localIso = (ms: number) => new Date(ms - new Date(ms).getTimezoneOffset() * 60_000).toISOString().slice(0, 19);

const live = {
  createDump: () => fetch(`${API}/dumps`, { method: "POST" }).then((r) => json<{ id: string }>(r)),
  status: (dump: string) =>
    fetch(`${API}/dumps/${dump}/status`).then((r) => json<Status>(r)),
  layout: (dump: string) => fetch(`${API}/dumps/${dump}/layout`).then((r) => json<Layout>(r)),
  search: (dump: string, q: string) =>
    fetch(`${API}/dumps/${dump}/search?q=${encodeURIComponent(q)}`).then((r) => json<{ id: string }[]>(r)),
  mosaic: (dump: string, photo: string, cols = 40) =>
    fetch(`${API}/dumps/${dump}/mosaic/${photo}/plan?cols=${cols}`).then((r) => json<MosaicPlan>(r)),
  namePerson: (dump: string, person: number, name: string) =>
    fetch(`${API}/dumps/${dump}/people/${person}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
    }).then((r) => json<{ name: string }>(r)),
  upload: (dump: string, uploader: string, files: File[]) => {
    const body = new FormData();
    body.set("uploader", uploader);
    files.forEach((f) => {
      body.append("files", f);
      body.append("taken", localIso(f.lastModified));
    });
    return fetch(`${API}/dumps/${dump}/photos`, { method: "POST", body }).then((r) => json<{ saved: number; skipped: number }>(r));
  },
};

/** The hosted demo reads saved files, except for the dump a visitor makes from their own photos. */
const hosted = Object.fromEntries((Object.keys(demoApi) as (keyof typeof demoApi)[]).map((call) => [
  call, (dump: string, ...rest: unknown[]) => ((dump === MINE ? localApi : demoApi)[call] as (...args: unknown[]) => unknown)(dump, ...rest),
])) as unknown as Pick<typeof live, keyof typeof demoApi>;

export const api: typeof live = DEMO ? { ...live, ...hosted } : live;
