// Names for groups of photos: the kind of place they have most of. Same rules as worker/dump_worker/labels.py.
import { assign, dot, mean, std } from "./math.ts";

const TOP_FIT = 2, MIN_Z = 0.8, SMALL_GROUP_Z = 2.4;
const MIN_FIT = 0.32; // the small CLIP model used here scores higher across the board than the worker's

export type Tag = { name: string; vec: Float32Array; nameable: boolean };

export class Tagger {
  private tags: Tag[];
  private raw: Float64Array[];
  private z: Float64Array[];
  constructor(tags: Tag[], vecs: Float32Array[]) {
    this.tags = tags;
    this.raw = vecs.map((v) => Float64Array.from(tags, (t) => dot(v, t.vec)));
    const m = mean(this.raw), s = std(this.raw, m);
    this.z = this.raw.map((r) => r.map((x, j) => (x - m[j]) / (s[j] + 1e-6)));
  }

  /** How well each tag names a group: -1000 unless it fits the photos and they have clearly more of it than the rest. */
  private scores(idx: number[]): number[] {
    const z = mean(idx.map((i) => this.z[i])), fit = mean(idx.map((i) => this.raw[i]));
    const ok = this.tags.map((_, j) => j).filter((j) => this.tags[j].nameable && fit[j] >= MIN_FIT).sort((a, b) => fit[b] - fit[a]).slice(0, TOP_FIT);
    const min = Math.max(MIN_Z, SMALL_GROUP_Z / Math.sqrt(idx.length));
    return this.tags.map((_, j) => (ok.includes(j) && z[j] >= min ? z[j] : -1000));
  }

  one(idx: number[]): string | null {
    const s = this.scores(idx), j = s.indexOf(Math.max(...s));
    return s[j] > -1000 ? this.tags[j].name : null;
  }

  /** Name several groups at once, no name used twice. */
  all(groups: number[][]): (string | null)[] {
    if (!groups.length) return [];
    const s = groups.map((g) => this.scores(g));
    return assign(s).map((j, i) => (j >= 0 && s[i][j] > -1000 ? this.tags[j].name : null));
  }
}
