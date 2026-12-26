"""2D layouts for each view. Every layout returns an (n, 2) array in roughly [-1, 1]."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))

# width / height a layout aims to fill: every view is laid out once for each, the frontend picks one
WIDE = 1.45  # a laptop window minus the panel
TALL = 0.62  # a phone held upright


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


def island_layout(labels: list, order: list | None = None, scores: list[float] | None = None,
                  aspect: float = WIDE) -> tuple[np.ndarray, dict, float]:
    """One island per label (people, uploaders), neighbours in `order` placed next to each other.

    Returns positions, {label: [cx, top_y]} so the frontend can place a label, and the cell size.
    """
    labels = list(labels)
    n = len(labels)
    counts = Counter(labels)
    keys = [k for k in (order or sorted(counts, key=lambda k: (-counts[k], str(k)))) if k in counts]
    if not keys:
        return np.zeros((n, 2)), {}, 1.0
    kid = {k: j for j, k in enumerate(keys)}
    ids = np.array([kid[lab] for lab in labels])
    a = 2 * np.pi * ids / len(keys) + np.pi / 2
    ring = np.stack([-np.cos(a), np.sin(a)], axis=1) if len(keys) > 1 else np.zeros((n, 2))
    pos, tops, cell = region_layout(ring, ids, list(scores) if scores is not None else [0.0] * n, aspect)
    return pos, {k: tops[kid[k]] for k in keys}, cell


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


SMALL_SET = 72  # photos below which the number of regions is read off the photos instead of a rule


def region_clusters(feats: np.ndarray, k: int | None = None) -> np.ndarray:
    """Group photos into regions for the Look view. K-means on scene features (see pipeline)."""
    n = len(feats)
    if n < 8:
        return np.full(n, -1)
    from sklearn.cluster import KMeans

    if n < SMALL_SET and not k:
        # 24 photos can be 2 places or 10, so no fixed rule fits: try each number of regions and
        # keep the one whose photos sit closest to their own region compared with the next one over
        from sklearn.metrics import silhouette_score

        tries = [KMeans(n_clusters=j, n_init=10, random_state=0).fit_predict(feats) for j in range(2, min(14, n // 2) + 1)]
        return max(tries, key=lambda labels: silhouette_score(feats, labels) if len(set(labels)) > 1 else -1.0)
    k = k or int(np.clip(round(np.sqrt(n / 2)), 2, 12))
    labels = KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(feats)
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


def disc(n: int) -> np.ndarray:
    """n cells of a unit square grid that together look round, nearest the middle first.

    Unlike a spiral, thumbnails on a grid neither overlap nor leave gaps, so tiles can fill their cell.
    """
    side = int(np.ceil(np.sqrt(n))) + 3
    best = None
    for off in ((0.0, 0.0), (0.5, 0.5), (0.5, 0.0)):  # center on a cell, a corner or an edge: take the rounder one
        g = np.arange(-side, side + 1)
        cells = np.stack(np.meshgrid(g + off[0], g + off[1]), axis=-1).reshape(-1, 2)
        r = np.hypot(*cells.T)
        pick = np.lexsort((np.arctan2(cells[:, 0], cells[:, 1]).round(6), r.round(6)))[:n]
        if best is None or r[pick].max() < best[0] - 1e-9:
            best = (r[pick].max(), cells[pick])
    return best[1] - (best[1].max(0) + best[1].min(0)) / 2


def region_layout(anchor_xy: np.ndarray, region_ids: np.ndarray, scores: list[float],
                  aspect: float = WIDE) -> tuple[np.ndarray, dict, float]:
    """Separated islands, one per region: each a round block of its photos (best shot in the middle).

    Islands start where their photos sit on the map, are pulled together and pushed apart until none
    touch, with clear space above each one for its label. Returns positions in [-1, 1],
    {region: [cx, top_y]} where top_y is the top edge of the island, and the size of one photo's cell.
    """
    region_ids = np.asarray(region_ids)
    n = len(region_ids)
    if n == 0:
        return np.zeros((0, 2)), {}, 1.0
    keys = sorted(set(region_ids.tolist()))
    blocks = {r: disc(int((region_ids == r).sum())) for r in keys}  # in cells
    # labels keep their size on screen while cells shrink as a dump grows, so in cells they get bigger
    label_h = 0.7 + 0.09 * np.sqrt(n)
    label_w = 0.3 * np.sqrt(n)
    radius = np.array([max(np.hypot(*blocks[r].T).max() + 0.7, label_w / 2) for r in keys]) + label_h / 2 + 0.15
    need = radius[:, None] + radius[None]
    np.fill_diagonal(need, 0)

    def separate(c: np.ndarray, rounds: int) -> np.ndarray:
        for _ in range(rounds):
            d = c[:, None] - c[None]
            dist = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(c))
            over = np.clip(need - dist, 0, None)
            if over.max() < 1e-3:
                break
            c = c + (d / dist[..., None] * over[..., None]).sum(1) * 0.35
        return c

    start = np.array([np.asarray(anchor_xy)[region_ids == r].mean(0) for r in keys], np.float64)
    start = (start - start.mean(0)) * radius.sum()  # spread out, keeping each island's direction
    start += np.random.default_rng(0).normal(0, 1e-3, start.shape)  # two islands can share an anchor
    pull = 0.05 * np.array([1 / aspect, aspect])
    best_size, centers = np.inf, start
    for turn in np.arange(0, np.pi, np.pi / 8) if len(keys) > 1 else [0.0]:  # which way up is arbitrary: keep the turn that fits best
        cos, sin = np.cos(turn), np.sin(turn)
        c = start @ np.array([[cos, sin], [-sin, cos]])
        for _ in range(250):
            c = separate(c * (1 - pull), 3)
        c = separate(c, 3000)
        w, h = (c + radius[:, None]).max(0) - (c - radius[:, None]).min(0)
        if max(w / aspect, h) < best_size - 1e-6:
            best_size, centers = max(w / aspect, h), c

    pos = np.zeros((n, 2))
    tops = {}
    for r, xy in zip(keys, centers):
        idx = np.where(region_ids == r)[0]
        idx = idx[np.argsort([-scores[i] for i in idx], kind="stable")]
        pos[idx] = blocks[r] + xy - [0, label_h / 2]  # the label takes the top of the island's circle
        tops[r] = [float(xy[0]), float(pos[idx][:, 1].max() + 0.5)]
    lo, hi = pos.min(0) - 0.5, pos.max(0) + 0.5
    mid, scale = (lo + hi) / 2, 1 / ((hi - lo) / 2).max()
    return (pos - mid) * scale, {r: [(t[0] - mid[0]) * scale, (t[1] - mid[1]) * scale] for r, t in tops.items()}, float(scale)
