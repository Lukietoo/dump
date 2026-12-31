// Group and order photos for the DOM views (gallery, carousel). The map gets positions from the
// worker; these views get sections, so both read the same "sort by" choice.
import type { Layout, Photo, View } from "./api";

const date = (iso: string) =>
  new Date(iso).toLocaleString("en-US", { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

export type Group = { key: string; title: string; note: string; photos: Photo[] };

const day = (iso: string) =>
  new Date(iso).toLocaleString("en-US", { weekday: "short", hour: "numeric", minute: "2-digit" });

const HUES: [string, number][] = [
  ["Reds", 15], ["Oranges", 40], ["Yellows", 65], ["Greens", 150], ["Teals", 195], ["Blues", 250], ["Purples", 290], ["Pinks", 345], ["Reds", 360],
];

const COLOR_ORDER = [...new Set(HUES.map(([n]) => n)), "Lights", "Darks"]; // greys go last, as on the map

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

export function groupPhotos(layout: Layout, sort: View, only?: ReadonlySet<string> | null): Group[] {
  const bucket = new Map<string, Group>();
  const add = (key: string, title: string, note: string, p: Photo) => {
    if (!bucket.has(key)) bucket.set(key, { key, title, note, photos: [] });
    bucket.get(key)!.photos.push(p);
  };
  for (const p of layout.photos) {
    // Section order depends on group sizes, so filtering after grouping changes the order.
    if (only && !only.has(p.id)) continue;
    if (sort === "similarity") {
      const r = layout.regions.find((x) => x.id === p.region);
      add(`r${p.region}`, r ? r.name ?? "" : "Everything else", "", p);
    } else if (sort === "people") {
      const who = layout.people.find((x) => x.id === p.person);
      if (who) add(`p${who.id}`, who.name, "", p);
      else if (p.faces.length) add("last-1", "Not sure who", "", p);
      else add("last-2", "No faces", "", p);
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
  else if (sort === "color") groups.sort((a, b) => COLOR_ORDER.indexOf(a.title) - COLOR_ORDER.indexOf(b.title));
  else {
    const last = (g: Group) => (g.key.startsWith("last-") ? Number(g.key.slice(5)) : g.title ? 0 : 1); // groups without a name after those with one
    groups.sort((a, b) => last(a) - last(b) || b.photos.length - a.photos.length);
  }
  return groups;
}

export function stepPhoto(layout: Layout, sort: View, hits: ReadonlySet<string> | null, current: Photo | null, dir: 1 | -1): Photo | null {
  if (!current) return null;
  // A dimmed photo can still be opened on the map. Only constrain a search hit.
  const only = hits?.has(current.id) ? hits : null;
  const photos = groupPhotos(layout, sort, only).flatMap((g) => g.photos);
  const k = photos.findIndex((p) => p.id === current.id);
  return k < 0 ? current : photos[(k + dir + photos.length) % photos.length];
}

/** A 10-slide carousel: the best shot from each group in turn, one per duplicate burst, in story order. */
export function pickCarousel(layout: Layout, sort: View, n = 10): Photo[] {
  const groups = groupPhotos(layout, sort).map((g) => g.photos.filter((p) => p.is_best).sort(byScore));
  const out: Photo[] = [];
  for (let round = 0; out.length < n && groups.some((g) => g.length > round); round++)
    for (const g of groups) if (g[round] && out.length < n) out.push(g[round]);
  return sort === "time" || sort === "similarity" ? out.sort(byTime) : out;
}

/** The photo the mosaic rebuilds: a face that fills the frame still reads when it's made of tiles. */
export function mosaicTarget(layout: Layout): Photo | null {
  const fill = (p: Photo) => {
    const side = Math.min(p.width, p.height); // thumbnails are the centered square of the photo
    const x0 = (p.width - side) / 2, y0 = (p.height - side) / 2;
    let best = 0;
    for (const { box: [x, y, w, h] } of p.faces) {
      if (x < x0 || y < y0 || x + w > x0 + side || y + h > y0 + side) continue; // cut off by the crop
      const off = Math.hypot(x + w / 2 - x0 - side / 2, y + h / 2 - y0 - side / 2) / side;
      best = Math.max(best, Math.min((w * h) / (side * side), 0.35) - 0.3 * off);
    }
    return best;
  };
  const pool = layout.photos.filter((p) => p.is_best);
  return pool.sort((a, b) => fill(b) - fill(a) || b.score - a.score)[0] ?? null;
}

export { day as formatTime, date as formatDate };
