"""Photo mosaic: rebuild a target photo out of the other photos' thumbnails."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


def _lab_mean(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((16, 16), Image.BILINEAR))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)


def plan_mosaic(target: Image.Image, tiles: list[Image.Image], cols: int = 48, reuse_penalty: float = 6.0) -> np.ndarray:
    """Assign a tile index to each grid cell. Returns a (rows, cols) int array.

    Cells are matched on mean LAB color. Each reuse of a tile adds `reuse_penalty` to its cost,
    which spreads the dump across the picture instead of one beige photo filling the sky.
    """
    w, h = target.size
    rows = max(1, round(cols * h / w))
    small = np.asarray(target.convert("RGB").resize((cols, rows), Image.BOX))
    cells = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    tile_lab = np.stack([_lab_mean(t) for t in tiles]).astype(np.float64)
    uses = np.zeros(len(tiles))
    plan = np.zeros(len(cells), int)
    rng = np.random.default_rng(0)
    for c in rng.permutation(len(cells)):  # random order so penalties don't sweep top-to-bottom
        cost = np.linalg.norm(tile_lab - cells[c], axis=1) + reuse_penalty * uses
        best = int(np.argmin(cost))
        plan[c] = best
        uses[best] += 1
    return plan.reshape(rows, cols)


def render_mosaic(plan: np.ndarray, tiles: list[Image.Image], target: Image.Image | None = None, tile_px: int = 32, tint: float = 0.25) -> Image.Image:
    """Draw the plan. An optional light tint toward the target cell color sharpens the likeness."""
    rows, cols = plan.shape
    thumbs = [np.asarray(ImageOps.fit(t.convert("RGB"), (tile_px, tile_px))) for t in tiles]
    out = np.zeros((rows * tile_px, cols * tile_px, 3), np.uint8)
    cell_rgb = None
    if target is not None and tint > 0:
        cell_rgb = np.asarray(target.convert("RGB").resize((cols, rows), Image.BOX)).astype(np.float32)
    for r in range(rows):
        for c in range(cols):
            t = thumbs[plan[r, c]].astype(np.float32)
            if cell_rgb is not None:
                t = t * (1 - tint) + cell_rgb[r, c] * tint
            out[r * tile_px : (r + 1) * tile_px, c * tile_px : (c + 1) * tile_px] = t.astype(np.uint8)
    return Image.fromarray(out)
