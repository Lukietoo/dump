// The sort itself: everything found in each photo in, one Layout out. The browser's version of
// process() in worker/dump_worker/pipeline.py, step for step.
import type { Layout, Photo, View } from "@/lib/api";
import { colorLayout, rgbToLab } from "./color.ts";
import { Tagger, type Tag } from "./labels.ts";
import { duplicateGroups, groupMap, islands, regionClusters, ring, TALL, WIDE } from "./layout.ts";
import { dot, mean, std } from "./math.ts";
import { clusterPeople } from "./people.ts";
import { moments, tallTimeLayout, timeLayout } from "./timeline.ts";
import type { PhotoIn, XY } from "./types.ts";

const UNSURE = -1, NOBODY = -2; // people islands for "a face we can't place" and "no face at all"
const MIN_SUBJECT = 6, MIN_MOMENTS = 3; // photos, and moments (or all of them, if there are fewer), of someone before we know their usual photo
const COLOR_SHARE = 0.15; // how much the light counts in Look, next to 1 for what the photo shows
const SAME_SHOT = 0.92; // CLIP similarity from which two photos are the same shot

/** Each photo measured against the usual photo of the same subject, so what's left is where it was taken. */
function minusSubject(rows: ArrayLike<number>[], subject: number[], moment: number[]): Float64Array[] {
  const m = mean(rows), out = rows.map((r) => Float64Array.from(r, (v, j) => v - m[j]));
  const need = Math.min(MIN_MOMENTS, new Set(moment).size); // photos sent in a chat lose their date and are all one moment
  for (const s of new Set(subject)) {
    const idx = subject.flatMap((x, i) => (x === s ? [i] : []));
    if (idx.length < MIN_SUBJECT || new Set(idx.map((i) => moment[i])).size < need) continue;
    const usual = mean(idx.map((i) => out[i]));
    for (const i of idx) for (let j = 0; j < usual.length; j++) out[i][j] -= usual[j];
  }
  return out;
}

/** What a photo shows (setting + light), not who is in it. */
export function sceneFeatures(photos: Pick<PhotoIn, "vec" | "colors">[], subject: number[], moment: number[]): Float64Array[] {
  const z = minusSubject(photos.map((p) => p.vec), subject, moment);
  const light = minusSubject(photos.map((p) => {
    const lab = p.colors.map((c) => rgbToLab(...c.rgb)), total = p.colors.reduce((t, c) => t + c.share, 0) || 1;
    return [0, 1, 2].map((j) => lab.reduce((t, c, i) => t + c[j] * p.colors[i].share, 0) / total);
  }), subject, moment);
  const s = std(light);
  return z.map((v, i) => {
    const len = Math.sqrt(dot(v, v)) + 1e-9, out = new Float64Array(v.length + 3);
    v.forEach((x, j) => { out[j] = x / len; });
    for (let j = 0; j < 3; j++) out[v.length + j] = (light[i][j] / (s[j] + 1e-6)) * Math.sqrt(COLOR_SHARE / 3);
    return out;
  });
}

const mostCommon = (xs: number[]): [number, number] => {
  const n = new Map<number, number>();
  for (const x of xs) n.set(x, (n.get(x) ?? 0) + 1);
  return [...n].sort((a, b) => b[1] - a[1])[0];
};

/** Sort a dump. Also returns each person's mean face, so a name can follow them into the next sort. */
export function sortDump(input: PhotoIn[], tags: Tag[], unreadable = 0): { layout: Layout; faces: Float64Array[] } {
  const photos = [...input].sort((a, b) => (a.id < b.id ? -1 : 1)); // so the result never depends on the order they came in
  const n = photos.length, all = photos.map((_, i) => i);
  const vecs = photos.map((p) => p.vec);

  // people
  const owner = photos.flatMap((p, i) => p.faces.map((face, k) => ({ i, k, face })));
  const { labels, people } = clusterPeople(owner.map((o) => o.face.vec));
  const who = photos.map((p) => p.faces.map(() => -1));
  owner.forEach((o, j) => { who[o.i][o.k] = labels[j]; });
  const area = (b: number[]) => b[2] * b[3];
  const main = photos.map((p, i) => p.faces.reduce((b, f, k) => (who[i][k] >= 0 && (b < 0 || area(f.box) > area(p.faces[b].box)) ? k : b), -1));
  const person = main.map((k, i) => (k < 0 ? -1 : who[i][k]));
  const subject = person.map((p, i) => (p >= 0 ? p : photos[i].faces.length ? UNSURE : NOBODY));

  // near-duplicates: the sharpest shot, with a bonus for faces, stands for its group
  const scores = photos.map((p) => Math.log1p(p.sharpness) + 0.5 * p.faces.length);
  const dup = duplicateGroups(vecs, SAME_SHOT), best = new Map<number, number>();
  for (const i of all) if (!best.has(dup[i]) || scores[i] > scores[best.get(dup[i])!]) best.set(dup[i], i);

  // moments
  const times = photos.map((p) => new Date(p.time).getTime()), moment = moments(times);
  const tagger = new Tagger(tags, vecs);
  const inMoment = Array.from({ length: Math.max(-1, ...moment) + 1 }, (_, m) => all.filter((i) => moment[i] === m));
  const momentName = inMoment.map((idx) => (inMoment.length > 1 ? tagger.one(idx) : null)); // one moment has no "rest" to stand out from

  // Look: places, their names, and which of them look alike
  const scene = sceneFeatures(photos, subject, moment);
  const region = regionClusters(scene);
  const names = new Map<number, string | null>();
  if (region.some((r) => r >= 0)) {
    const size = (r: number) => region.filter((x) => x === r).length;
    const ids = [...new Set(region)].sort((a, b) => size(b) - size(a) || a - b);
    const groups = ids.map((r) => all.filter((i) => region[i] === r));
    const given = tagger.all(groups), used = new Map<string, number>();
    ids.forEach((r, g) => {
      const name = given[g] ?? plainName(groups[g]);
      const same = name && used.get(name);
      if (typeof same === "number") return groups[g].forEach((i) => { region[i] = same; }); // two groups we can't tell apart in words are one to the reader...
      names.set(r, name);
      if (name) used.set(name, r); // ...but not two groups we have no words for
    });
    inMoment.forEach((idx, m) => { // a moment too mixed to name goes by the place most of it shows
      const [r, count] = mostCommon(idx.map((i) => region[i])), name = names.get(r);
      if (!momentName[m] && inMoment.length > 1 && name && given.includes(name) && count >= idx.length / 2) momentName[m] = name;
    });
  }
  function plainName(idx: number[]): string | null {
    if (idx.length < 3) return null; // "dinner faces" over a single face says less than the photo does
    const faces = idx.filter((i) => photos[i].faces.length).length >= 0.6 * idx.length;
    const [m, count] = mostCommon(idx.map((i) => moment[i])), from = count >= idx.length / 2 ? momentName[m] : null;
    return from && (faces ? `${from} faces` : `more ${from}`);
  }

  // where every photo goes in every view: once for a wide screen, once for a phone
  const uploaders = [...new Set(photos.map((p) => p.uploader))];
  const shot = (u: string) => photos.filter((p) => p.uploader === u).length;
  uploaders.sort((a, b) => shot(b) - shot(a) || (a < b ? -1 : 1));
  const by = photos.map((p) => uploaders.indexOf(p.uploader));
  const map = n ? groupMap(scene, region) : new Map<number, XY>();
  const everyone = [...people.keys(), UNSURE, NOBODY];
  const views = (aspect: number) => ({
    similarity: islands(region, map, scores, aspect),
    people: ring(subject, everyone, scores, aspect),
    time: aspect === TALL ? tallTimeLayout(times, moment, aspect) : timeLayout(times, moment),
    color: colorLayout(photos.map((p) => p.signature), aspect === TALL ? aspect : undefined),
    uploader: ring(by, uploaders.map((_, u) => u), scores, aspect),
  });
  const wide = views(WIDE), tall = views(TALL);
  const VIEWS = Object.keys(wide) as View[];
  const spots = (v: typeof wide, i: number) => Object.fromEntries(VIEWS.map((k) => [k, v[k].pos[i]])) as Photo["pos"];
  const cells = (v: typeof wide) => Object.fromEntries(VIEWS.map((k) => [k, v[k].cell])) as Layout["cells"];
  const corner = (v: typeof wide, idx: number[]): XY => [Math.min(...idx.map((i) => v.time.pos[i][0])), Math.max(...idx.map((i) => v.time.pos[i][1]))];

  const layout: Layout = {
    version: 4,
    cells: cells(wide),
    cells_tall: cells(tall),
    photos: photos.map((p, i) => ({
      id: p.id, file: p.file, uploader: p.uploader, time: p.time, width: p.width, height: p.height,
      colors: p.colors, signature: p.signature, person: person[i], moment: moment[i], region: region[i],
      score: scores[i], dup_group: dup[i], is_best: best.get(dup[i]) === i,
      faces: p.faces.map((f, k) => ({ box: f.box, score: f.score, person: who[i][k] })),
      pos: spots(wide, i), pos_tall: spots(tall, i),
    })),
    people: people.map((_, id) => {
      const cover = owner.filter((_, j) => labels[j] === id).reduce((a, b) => (area(b.face.box) * b.face.score > area(a.face.box) * a.face.score ? b : a));
      return {
        id, name: `Person ${id + 1}`, cover_photo: photos[cover.i].id, cover_box: cover.face.box,
        count: person.filter((p) => p === id).length, center: wide.people.tops.get(id) ?? null,
      };
    }),
    uploaders: uploaders.map((name, u) => ({ name, center: wide.uploader.tops.get(u)!, count: shot(name) })),
    regions: [...names].map(([id, name]) => ({
      id, name, count: region.filter((r) => r === id).length, center: wide.similarity.tops.get(id)!, center_tall: tall.similarity.tops.get(id)!,
    })),
    moments: inMoment.map((idx, id) => {
      const t = idx.map((i) => photos[i].time).sort();
      return { id, start: t[0], end: t[t.length - 1], count: idx.length, name: momentName[id], center: corner(wide, idx), center_tall: corner(tall, idx) };
    }),
    stats: { photos: n, faces: owner.length, people: people.length, unreadable },
  };
  return { layout, faces: people };
}
