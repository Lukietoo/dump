"""Save a sorted dump as plain files, so the site can show it with no worker behind it (GitHub Pages).

Everything the page would ask the worker for is worked out now: the layout, the mosaic, and a short
list of searches. Uploading needs the real worker.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .embed import search
from .imageio import load_rgb
from .mosaic import mosaic_view

# picked by hand for the demo dump: words its photos answer well
SEARCHES = [
    "beach", "sunset", "sunset over the ocean", "ocean waves", "waves", "palm trees", "umbrella", "sand", "cliffs",
    "forest", "trees", "redwoods", "hiking trail", "boardwalk", "road", "road trip", "car ride", "vintage car",
    "camping", "campfire", "fire", "cabin", "string lights", "neon lights", "neon sign",
    "breakfast", "brunch", "pancakes", "waffles", "berries", "coffee", "tacos", "street food", "food", "drinks", "cocktail",
    "dance floor", "party", "concert", "disco ball", "confetti", "balloons",
    "red hair", "curly hair", "glasses", "sunglasses", "mustache", "white sweater", "green jacket", "yellow dress",
]


def export_static(out: str | Path, dest: str | Path, embedder, mosaic_of: str, searches: list[str] = SEARCHES, cols: int = 64) -> dict:
    """Copy the sorted dump in `out` to `dest`. `mosaic_of` is the id of the photo the mosaic rebuilds."""
    out, dest = Path(out), Path(dest)
    layout = json.loads((out / "layout.json").read_text())
    ids = [p["id"] for p in layout["photos"]]
    if mosaic_of not in ids:
        raise ValueError(f"no photo {mosaic_of} in {out}")
    vecs = np.load(out / "embeddings.npy")
    dest.mkdir(parents=True, exist_ok=True)
    for size in ("thumbs", "large"):
        shutil.rmtree(dest / size, ignore_errors=True)
        (dest / size).mkdir()
        for i in ids:
            shutil.copyfile(out / size / f"{i}.jpg", dest / size / f"{i}.jpg")
    others = [i for i in ids if i != mosaic_of] or ids
    tiles = [load_rgb(out / "thumbs" / f"{i}.jpg") for i in others]
    view = mosaic_view(mosaic_of, load_rgb(out / "thumbs" / f"{mosaic_of}.jpg"), others, tiles, cols)
    found = {q: [ids[i] for i, _ in search(embedder.text(q), vecs)] for q in searches}
    for name, data in (("layout", layout), ("mosaic", view), ("search", found)):
        (dest / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
    return found
