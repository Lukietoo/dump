// Client for the FastAPI worker (worker/dump_worker/api.py).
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
};

export type Layout = {
  version: number;
  photos: Photo[];
  people: { id: number; name: string; cover_photo: string; cover_box: number[]; count: number; center: [number, number] | null }[];
  uploaders: { name: string; center: [number, number]; count: number }[];
  regions: { id: number; name: string; count: number; center: [number, number] }[];
  moments: { id: number; start: string; end: string; count: number; name: string | null; center: [number, number] }[];
  stats: Record<string, number>;
};

export type MosaicPlan = { target: string; rows: number; cols: number; cells: string[]; colors: string[] };

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const largeUrl = (dump: string, id: string) => `${API}/dumps/${dump}/large/${id}.jpg`;
export const thumbUrl = (dump: string, id: string) => `${API}/dumps/${dump}/thumbs/${id}.jpg`;

export const api = {
  createDump: () => fetch(`${API}/dumps`, { method: "POST" }).then((r) => json<{ id: string }>(r)),
  status: (dump: string) =>
    fetch(`${API}/dumps/${dump}/status`).then((r) => json<{ photos: number; processing: boolean; version: number }>(r)),
  layout: (dump: string) => fetch(`${API}/dumps/${dump}/layout`).then((r) => json<Layout>(r)),
  search: (dump: string, q: string) =>
    fetch(`${API}/dumps/${dump}/search?q=${encodeURIComponent(q)}`).then((r) => json<{ id: string; score: number }[]>(r)),
  mosaic: (dump: string, photo: string, cols = 40) =>
    fetch(`${API}/dumps/${dump}/mosaic/${photo}/plan?cols=${cols}`).then((r) => json<MosaicPlan>(r)),
  upload: (dump: string, uploader: string, files: File[]) => {
    const body = new FormData();
    body.set("uploader", uploader);
    files.forEach((f) => body.append("files", f));
    return fetch(`${API}/dumps/${dump}/photos`, { method: "POST", body }).then((r) => json<{ saved: number }>(r));
  },
};
