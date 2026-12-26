// The hosted demo: one dump sorted ahead of time (`python -m dump_worker export`) and served as plain
// files, so the page runs on GitHub Pages with no worker. Same calls as the live client in api.ts.
import type { Layout, MosaicPlan, Status } from "./api";

export const DEMO = process.env.NEXT_PUBLIC_DEMO === "1";
export const CODE_URL = "https://github.com/Lukietoo/dump";
export const FILES = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/demo`;

async function file<T>(name: string): Promise<T> {
  const res = await fetch(`${FILES}/${name}.json`);
  if (!res.ok) throw new Error(`${name}.json: ${res.status}`);
  return res.json() as Promise<T>;
}

/** The saved search that fits what was typed so far: the same words, the start of them, or one inside a longer phrase. */
export function savedSearch(typed: string, saved: string[]): string | null {
  const q = typed.trim().toLowerCase().replace(/\s+/g, " ");
  if (saved.includes(q)) return q;
  const longest = [...saved].sort((a, b) => b.length - a.length);
  const starts = q.length > 2 && longest.findLast((s) => s.startsWith(q)); // shortest one that begins this way
  return starts || (longest.find((s) => ` ${q} `.includes(` ${s} `)) ?? null);
}

let searches: Promise<Record<string, string[]>> | null = null;
const names = new Map<number, string>(); // people named by this visitor, until they leave the page
let version = 1;

export const demoApi = {
  status: async (): Promise<Status> => ({ photos: 0, sorted: 0, processing: false, version, error: null }),
  layout: async () => {
    const layout = await file<Layout>("layout");
    for (const p of layout.people)
      if (names.has(p.id)) {
        p.named = !!names.get(p.id);
        p.name = names.get(p.id) || `Person ${p.id + 1}`;
      }
    return layout;
  },
  mosaic: () => file<MosaicPlan>("mosaic"),
  search: async (_dump: string, q: string) => {
    searches ??= file<Record<string, string[]>>("search").catch((e) => { searches = null; throw e; });
    const found = await searches;
    const known = savedSearch(q, Object.keys(found));
    if (!known) throw new Error("not one of the saved searches");
    return found[known].map((id) => ({ id }));
  },
  namePerson: async (_dump: string, person: number, name: string) => {
    names.set(person, name);
    version++;
    return { name };
  },
};
