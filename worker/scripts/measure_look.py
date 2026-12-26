"""How well does Look group real photos by place?

Makes trips out of SUN397 (real photos, each labeled with the kind of place it shows): 8 places a trip,
6 to 16 photos of each, and small sets with 2 to 4 of each. Then it checks the groups against the labels.

    pip install pyarrow
    python scripts/measure_look.py            # downloads about 1 GB the first time

There are no recurring people in these photos, so this says nothing about photos of your friends.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).parents[1]))
from dump_worker.color import dominant_colors  # noqa: E402
from dump_worker.embed import ClipEmbedder  # noqa: E402
from dump_worker.layout import region_clusters  # noqa: E402
from dump_worker.pipeline import NOBODY, scene_features, tagger_for  # noqa: E402

URL = "https://huggingface.co/datasets/dpdl-benchmark/sun397/resolve/main/data/test-0000{}-of-00008.parquet"
CACHE = Path.home() / ".cache" / "dump-sun397"
PLACES = 56  # the places with the most photos, minus near-synonyms a person would also mix up
SKIP = {"house", "dining_room", "warehouse/indoor", "conference_room", "tower", "abbey", "hotel_room", "doorway/outdoor", "booth/indoor", "lobby"}
TRIPS = 48


def load() -> dict[str, list[Image.Image]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = defaultdict(list)
    for k in (0, 1):
        f = CACHE / f"{k}.parquet"
        if not f.exists():
            urllib.request.urlretrieve(URL.format(k), f)
        table = pq.ParquetFile(f)
        names = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        for batch in table.iter_batches(batch_size=200):
            for img, label in zip(batch.column("image"), batch.column("label")):
                raw[names[label.as_py()].split("/", 2)[2]].append(img.as_py()["bytes"])
    kept = sorted((p for p in raw if p not in SKIP), key=lambda p: (-len(raw[p]), p))[:PLACES]
    out = {}
    for p in kept:
        out[p] = [Image.open(io.BytesIO(b)).convert("RGB") for b in raw[p][:16]]
        for im in out[p]:
            im.thumbnail((640, 640))
    return out


def main() -> None:
    photos = load()
    place = np.array([p for p, ims in photos.items() for _ in ims])
    imgs = [im for ims in photos.values() for im in ims]
    embedder = ClipEmbedder()
    emb = embedder.images(imgs)
    with ThreadPoolExecutor(4) as ex:
        records = [{"colors": c} for c in ex.map(dominant_colors, imgs)]
    tagger = tagger_for(embedder)
    print(f"{len(imgs)} photos of {len(photos)} places")
    for kind, fewest, most in (("trips", 6, 16), ("small sets", 2, 4)):
        rng = np.random.default_rng(0)
        scores = []
        for t in range(TRIPS):
            x = np.concatenate([rng.permutation(np.where(place == p)[0])[: rng.integers(fewest, most + 1)] for p in rng.choice(list(photos), 8, replace=False)])
            moments = np.unique(place[x], return_inverse=True)[1].tolist()
            groups = region_clusters(scene_features(emb[x], [records[i] for i in x], [NOBODY] * len(x), moments))
            scores.append(adjusted_rand_score(place[x], groups))
            if t < 3 and kind == "trips":
                z, raw = tagger.zscores(emb[x]), tagger.affinity(emb[x])
                ids = sorted(set(groups.tolist()))
                for r, name in zip(ids, tagger.name_groups([(z[groups == r], raw[groups == r]) for r in ids])):
                    real, n = np.unique(place[x][groups == r], return_counts=True)
                    print(f"  trip {t + 1}: {str(name):22s} {', '.join(f'{k} {real[k_]}' for k_, k in sorted(enumerate(n), key=lambda q: -q[1])[:3])}")
        print(f"{TRIPS} {kind}, {fewest} to {most} photos a place: adjusted Rand index {np.mean(scores):.2f} on average, {np.min(scores):.2f} at worst")


if __name__ == "__main__":
    main()
