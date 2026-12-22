"""2D layouts for each view. Every layout returns an (n, 2) array in roughly [-1, 1]."""
from __future__ import annotations

import math

import numpy as np

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


def normalize(xy: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Center and scale points into [-1+margin, 1-margin], keeping aspect ratio."""
    xy = np.asarray(xy, np.float64)
    if len(xy) == 0:
        return xy.reshape(0, 2)
    xy = xy - (xy.max(0) + xy.min(0)) / 2
    span = np.abs(xy).max()
    if span < 1e-9:
        return np.zeros_like(xy)
    return xy / span * (1 - margin)


def spiral(n: int, center=(0.0, 0.0), spacing: float = 0.05) -> np.ndarray:
    """Phyllotaxis spiral: n evenly packed points around a center (sunflower layout)."""
    i = np.arange(n)
    r = spacing * np.sqrt(i + 0.5)
    a = i * GOLDEN_ANGLE
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], axis=1)


def duplicate_groups(emb: np.ndarray, threshold: float = 0.92) -> np.ndarray:
    """Union-find over pairs with cosine similarity >= threshold. Returns a group id per photo."""
    n = len(emb)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if n:
        sims = emb @ emb.T
        ii, jj = np.where(np.triu(sims >= threshold, k=1))
        for a, b in zip(ii, jj):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots], dtype=int)


def similarity_layout(emb: np.ndarray, seed: int = 42) -> np.ndarray:
    """UMAP of CLIP embeddings to 2D (cosine metric). Small sets fall back to a spiral."""
    n = len(emb)
    if n < 5:
        return normalize(spiral(n)) if n > 1 else np.zeros((n, 2))
    import umap

    reducer = umap.UMAP(
        n_neighbors=min(15, n - 1), min_dist=0.25, metric="cosine", random_state=seed, init="random" if n < 20 else "spectral"
    )
    xy = normalize(reducer.fit_transform(emb))
    return normalize(declutter(xy, thumb_spacing(n) * 0.9))


def island_layout(labels: list, order: list | None = None, scores: list[float] | None = None) -> tuple[np.ndarray, dict]:
    """One spiral island per label, islands placed on a ring by size (largest first).

    Returns positions and {label: [cx, top_y]} so the frontend can place a label.
    """
    labels = list(labels)
    n = len(labels)
    counts: dict = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    keys = [k for k in (order or sorted(counts, key=lambda k: (-counts[k], str(k)))) if k in counts]
    pos = np.zeros((n, 2))
    centers: dict = {}
    if not keys:
        return pos, centers
    if len(keys) == 1:
        ring = [(0.0, 0.0)]
    else:
        radius = 1.0
        ring = [(radius * math.cos(2 * math.pi * k / len(keys) - math.pi / 2), radius * math.sin(2 * math.pi * k / len(keys) - math.pi / 2)) for k in range(len(keys))]
    # Pack the islands tightly (sized by photo count, pushed apart until they don't touch) instead
    # of fixing them on a wide ring, so the photos fill the screen and faces stay readable.
    kid = {k: j for j, k in enumerate(keys)}
    ids = np.array([kid[lab] for lab in labels])
    anchors = np.array(ring, np.float64)[ids]
    pos, tops = region_layout(anchors, ids, list(scores) if scores is not None else [0.0] * n)
    centers = {k: tops[kid[k]] for k in keys}
    return pos, centers


def declutter(pos: np.ndarray, min_dist: float, iters: int = 80, seed: int = 0) -> np.ndarray:
    """Push apart points closer than min_dist (thumbnails shouldn't hide each other), keep the shape."""
    pos = np.array(pos, np.float64).reshape(-1, 2)
    n = len(pos)
    if n < 2:
        return pos
    pos += np.random.default_rng(seed).normal(0, min_dist * 0.01, pos.shape)
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6) + np.eye(n) * 1e3
        push = np.clip(min_dist - dist, 0, None) / dist
        if not push.any():
            break
        pos += 0.5 * (d * push[..., None]).sum(1)
    return pos


def thumb_spacing(n: int) -> float:
    """Spacing that lets n thumbnails share the unit square without overlapping much."""
    return float(np.clip(1.6 / np.sqrt(max(n, 1)), 0.05, 0.24))


def region_clusters(feats: np.ndarray, k: int | None = None) -> np.ndarray:
    """Group photos into regions for the Look view. K-means on scene features (see pipeline)."""
    n = len(feats)
    if n < 8:
        return np.full(n, -1)
    from sklearn.cluster import KMeans

    k = k or int(np.clip(round(np.sqrt(n / 3)), 2, 12))
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(feats)
    # k-means on a fixed k tends to merge two real scenes into one oversized region.
    # Bisect any region more than twice the median size (one pass, so it can't cascade).
    sizes = np.bincount(labels, minlength=k)
    med = np.median(sizes)
    nxt = k
    for r in range(k):
        idx = np.where(labels == r)[0]
        if len(idx) >= 16 and len(idx) > 2 * med:
            sub = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(feats[idx])
            labels[idx[sub == 1]] = nxt
            nxt += 1
    return labels


def region_layout(anchor_xy: np.ndarray, region_ids: np.ndarray, scores: list[float]) -> tuple[np.ndarray, dict]:
    """Separated islands, one per region: each a sunflower of its photos (best shot in the middle),
    placed where that region sits on the UMAP map, then pushed apart until no two islands touch.

    Returns positions in [-1, 1] and {region: [cx, top_y]} for labels.
    """
    n = len(region_ids)
    pos = np.zeros((n, 2))
    keys = sorted(set(region_ids.tolist()))
    if n == 0:
        return pos, {}
    spacing = 1.0
    radius = {r: spacing * np.sqrt((region_ids == r).sum() + 0.5) + spacing for r in keys}
    centers = np.array([anchor_xy[region_ids == r].mean(0) for r in keys], np.float64)
    # scale anchors up to island units, then relax overlaps between circles
    centers *= sum(radius.values()) / max(len(keys), 1) * 2.2
    rad = np.array([radius[r] for r in keys])
    for _ in range(300):
        moved = False
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                d = centers[b] - centers[a]
                dist = np.linalg.norm(d) + 1e-9
                need = rad[a] + rad[b] + 0.8 * spacing
                if dist < need:
                    push = (need - dist) / 2 * d / dist
                    centers[a] -= push
                    centers[b] += push
                    moved = True
        if not moved:
            break
    tops = {}
    for r, c in zip(keys, centers):
        idx = np.where(region_ids == r)[0]
        idx = idx[np.argsort([-scores[i] for i in idx])]
        pos[idx] = spiral(len(idx), c, spacing)
        tops[r] = [float(c[0]), float(pos[idx][:, 1].max() + spacing * 1.2)]
    shift = (pos.max(0) + pos.min(0)) / 2
    scale = 0.95 / (np.abs(pos - shift).max() or 1.0)
    pos = (pos - shift) * scale
    tops = {r: [(v[0] - shift[0]) * scale, (v[1] - shift[1]) * scale] for r, v in tops.items()}
    return pos, tops
