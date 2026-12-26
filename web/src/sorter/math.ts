// The few pieces of numpy / scikit-learn the sort needs.

/** Small seeded random generator (mulberry32), so the same photos always sort the same way. */
export function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function dist2(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

export function mean(rows: ArrayLike<number>[], dim = rows[0]?.length ?? 0): Float64Array {
  const m = new Float64Array(dim);
  for (const r of rows) for (let j = 0; j < dim; j++) m[j] += r[j];
  for (let j = 0; j < dim; j++) m[j] /= rows.length || 1;
  return m;
}

export function std(rows: ArrayLike<number>[], m = mean(rows)): Float64Array {
  const s = new Float64Array(m.length);
  for (const r of rows) for (let j = 0; j < m.length; j++) s[j] += (r[j] - m[j]) ** 2;
  for (let j = 0; j < m.length; j++) s[j] = Math.sqrt(s[j] / (rows.length || 1));
  return s;
}

export function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b), k = s.length >> 1;
  return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
}

/** k-means++ with restarts; returns the labels of the tightest run. */
export function kmeans(rows: ArrayLike<number>[], k: number, { restarts = 10, iters = 100, seed = 0 } = {}): { labels: number[]; centers: Float64Array[] } {
  const n = rows.length, rng = random(seed);
  let best = { labels: new Array<number>(n).fill(0), centers: [] as Float64Array[] }, bestCost = Infinity;
  for (let run = 0; run < restarts; run++) {
    const centers: Float64Array[] = [Float64Array.from(rows[Math.floor(rng() * n)])];
    const near = rows.map((r) => dist2(r, centers[0]));
    while (centers.length < k) {
      let total = 0;
      for (const d of near) total += d;
      let pick = rng() * total, i = 0;
      while (i < n - 1 && (pick -= near[i]) > 0) i++;
      const c = Float64Array.from(rows[i]);
      centers.push(c);
      for (let j = 0; j < n; j++) near[j] = Math.min(near[j], dist2(rows[j], c));
    }
    const labels = new Array<number>(n).fill(-1);
    let cost = 0;
    for (let it = 0; it < iters; it++) {
      let moved = false;
      cost = 0;
      for (let i = 0; i < n; i++) {
        let b = 0, bd = Infinity;
        for (let c = 0; c < k; c++) {
          const d = dist2(rows[i], centers[c]);
          if (d < bd) { bd = d; b = c; }
        }
        cost += bd;
        if (labels[i] !== b) { labels[i] = b; moved = true; }
      }
      if (!moved) break;
      for (let c = 0; c < k; c++) {
        const mine = rows.filter((_, i) => labels[i] === c);
        if (mine.length) centers[c] = mean(mine);
      }
    }
    if (cost < bestCost - 1e-9) {
      bestCost = cost;
      best = { labels, centers };
    }
  }
  return best;
}

/** Average-link clustering on cosine distance: joins the closest two groups until none are nearer than `cut`. */
export function averageLink(vecs: ArrayLike<number>[], cut: number): number[] {
  const n = vecs.length;
  const d = vecs.map((a) => Float64Array.from(vecs, (b) => 1 - dot(a, b)));
  const size = new Array<number>(n).fill(1), alive = Array.from({ length: n }, (_, i) => i), group = Array.from({ length: n }, (_, i) => i);
  const nn = new Array<number>(n).fill(-1); // each group's nearest other group
  const find = (i: number) => {
    let b = -1;
    for (const j of alive) if (j !== i && (b < 0 || d[i][j] < d[i][b])) b = j;
    nn[i] = b;
  };
  alive.forEach(find);
  while (alive.length > 1) {
    let a = alive[0];
    for (const i of alive) if (d[i][nn[i]] < d[a][nn[a]]) a = i;
    const b = nn[a];
    if (d[a][b] > cut) break;
    for (const j of alive) if (j !== a && j !== b) d[a][j] = d[j][a] = (size[a] * d[a][j] + size[b] * d[b][j]) / (size[a] + size[b]);
    size[a] += size[b];
    alive.splice(alive.indexOf(b), 1);
    for (let i = 0; i < n; i++) if (group[i] === b) group[i] = a;
    if (alive.length < 2) break;
    find(a);
    for (const j of alive) if (j !== a && (nn[j] === a || nn[j] === b || d[j][a] < d[j][nn[j]])) find(j);
  }
  const ids = new Map<number, number>();
  return group.map((g) => ids.get(g) ?? (ids.set(g, ids.size), ids.size - 1));
}

const NO_COLUMN = -1e6;

/** Best one-to-one assignment of rows to columns by total score (Hungarian algorithm). -1: more rows than columns. */
export function assign(score: number[][]): number[] {
  const n = score.length, real = score[0]?.length ?? 0, m = Math.max(n, real); // spare columns, so every row can get one
  const at = (i: number, j: number) => (j < real ? score[i][j] : NO_COLUMN);
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1), row = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    row[0] = i;
    let j0 = 0;
    const min = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = row[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = -at(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < min[j]) { min[j] = cur; way[j] = j0; }
        if (min[j] < delta) { delta = min[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[row[j]] += delta; v[j] -= delta; }
        else min[j] -= delta;
      }
      j0 = j1;
    } while (row[j0] !== 0);
    do {
      const j1 = way[j0];
      row[j0] = row[j1];
      j0 = j1;
    } while (j0);
  }
  const out = new Array<number>(n).fill(-1);
  for (let j = 1; j <= real; j++) if (row[j]) out[row[j] - 1] = j - 1;
  return out;
}
