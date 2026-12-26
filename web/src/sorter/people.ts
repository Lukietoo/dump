// Faces grouped into people. Same rules and cut-offs as worker/dump_worker/faces.py, which explains them.
import { averageLink, dot, mean } from "./math.ts";

const LINK = 0.35, MERGE = 0.5, ASSIGN = 0.35, MARGIN = 0.05, MIN_FACES = 3;

const unit = (v: Float64Array) => {
  const len = Math.sqrt(dot(v, v)) + 1e-9;
  return v.map((x) => x / len);
};

/** A person number per face (0 has the most faces, -1 is nobody we can place) and each person's mean face. */
export function clusterPeople(faces: Float32Array[]): { labels: number[]; people: Float64Array[] } {
  const labels = new Array<number>(faces.length).fill(-1);
  if (faces.length < MIN_FACES) return { labels, people: [] };
  const groups = averageLink(faces, 1 - LINK);
  let sets = [...new Set(groups)].map((g) => groups.flatMap((x, i) => (x === g ? [i] : []))).filter((s) => s.length >= MIN_FACES);
  const face = (s: number[]) => unit(mean(s.map((i) => faces[i])));

  let centers = sets.map(face);
  for (;;) { // the same friend laughing and in profile tends to split: join groups whose mean faces agree
    let a = -1, b = -1, top = MERGE;
    for (let i = 0; i < sets.length; i++)
      for (let j = i + 1; j < sets.length; j++) {
        const s = dot(centers[i], centers[j]);
        if (s >= top) { top = s; a = i; b = j; }
      }
    if (a < 0) break;
    sets[a] = [...sets[a], ...sets[b]];
    sets = sets.filter((_, i) => i !== b);
    centers = sets.map(face);
  }

  sets.forEach((s, p) => s.forEach((i) => { labels[i] = p; }));
  if (sets.length)
    faces.forEach((f, i) => { // leftover faces join the person they clearly match
      if (labels[i] >= 0) return;
      const sims = centers.map((c) => dot(f, c)), best = sims.indexOf(Math.max(...sims));
      const second = Math.max(-1, ...sims.filter((_, k) => k !== best));
      if (sims[best] > ASSIGN && (sims.length === 1 || sims[best] - second > MARGIN)) labels[i] = best;
    });

  const count = sets.map((_, p) => labels.filter((l) => l === p).length);
  const rank = sets.map((_, p) => p).sort((a, b) => count[b] - count[a] || a - b);
  const out = labels.map((l) => (l < 0 ? -1 : rank.indexOf(l)));
  return { labels: out, people: rank.map((_, p) => unit(mean(faces.filter((_, i) => out[i] === p)))) };
}
