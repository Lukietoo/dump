// Group and order photos for the DOM views (gallery, carousel). The map gets positions from the
// worker; these views get sections, so both read the same "sort by" choice.
import type { Layout, Photo, View } from "./api";

export type Group = { key: string; title: string; note: string; photos: Photo[] };

const day = (iso: string) =>
  new Date(iso).toLocaleString("en-US", { weekday: "short", hour: "numeric", minute: "2-digit" });

const HUES: [string, number][] = [
  ["Reds", 15], ["Oranges", 40], ["Yellows", 65], ["Greens", 150], ["Teals", 195], ["Blues", 250], ["Purples", 290], ["Pinks", 345], ["Reds", 360],
];

function colorBin(rgb: number[]): string {
  const [r, g, b] = rgb.map((v) => v / 255);
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
  if (d < 0.12 || max < 0.18) return max > 0.6 ? "Lights" : "Darks";
  let h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  h = (h * 60 + 360) % 360;
  return HUES.find(([, edge]) => h <= edge)![0];
}

const byScore = (a: Photo, b: Photo) => Number(b.is_best) - Number(a.is_best) || b.score - a.score;
const byTime = (a: Photo, b: Photo) => a.time.localeCompare(b.time);

export function groupPhotos(layout: Layout, sort: View): Group[] {
  const bucket = new Map<string, Group>();
  const add = (key: string, title: string, note: string, p: Photo) => {
    if (!bucket.has(key)) bucket.set(key, { key, title, note, photos: [] });
    bucket.get(key)!.photos.push(p);
  };
  for (const p of layout.photos) {
    if (sort === "similarity") {
      const r = layout.regions.find((x) => x.id === p.region);
      add(`r${p.region}`, r ? r.name : "Everything else", "", p);
    } else if (sort === "people") {
      const who = layout.people.find((x) => x.id === p.person);
      add(`p${p.person}`, who ? who.name : "No one in frame", "", p);
    } else if (sort === "time") {
      const m = layout.moments.find((x) => x.id === p.moment)!;
      add(`m${p.moment}`, m.name ?? `Moment ${m.id + 1}`, day(m.start), p);
    } else if (sort === "color") {
      const bin = colorBin(p.signature);
      add(bin, bin, "", p);
    } else {
      add(`u${p.uploader}`, p.uploader, "", p);
    }
  }
  const groups = [...bucket.values()];
  for (const g of groups) {
    g.photos.sort(sort === "time" ? byTime : byScore);
    if (!g.note) g.note = `${g.photos.length} photo${g.photos.length === 1 ? "" : "s"}`;
    else g.note += ` · ${g.photos.length}`;
  }
  if (sort === "time") groups.sort((a, b) => byTime(a.photos[0], b.photos[0]));
  else if (sort === "color") groups.sort((a, b) => HUES.findIndex(([n]) => n === a.title) - HUES.findIndex(([n]) => n === b.title));
  else groups.sort((a, b) => Number(a.key.endsWith("-1")) - Number(b.key.endsWith("-1")) || b.photos.length - a.photos.length);
  return groups;
}

/** A 10-slide carousel: the best shot from each group in turn, one per duplicate burst, in story order. */
export function pickCarousel(layout: Layout, sort: View, n = 10): Photo[] {
  const groups = groupPhotos(layout, sort).map((g) => g.photos.filter((p) => p.is_best).sort(byScore));
  const out: Photo[] = [];
  for (let round = 0; out.length < n && groups.some((g) => g.length > round); round++)
    for (const g of groups) if (g[round] && out.length < n) out.push(g[round]);
  return sort === "time" || sort === "similarity" ? out.sort(byTime) : out;
}

export { day as formatTime };
