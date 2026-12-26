"""Photo mosaic: rebuild a target photo out of the other photos' thumbnails."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


CHROMA = np.array([1.0, 1.8, 1.8])  # a wrong hue (teal cheeks) looks worse than a wrong brightness


def _lab_mean(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((16, 16), Image.BILINEAR))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)


def plan_mosaic(target: Image.Image, tiles: list[Image.Image], cols: int = 48, reuse_penalty: float = 10.0) -> np.ndarray:
    """Assign a tile index to each grid cell. Returns a (rows, cols) int array.

    Cells are matched on mean LAB color. A tile used as often as an even split would use it costs
    `reuse_penalty` more, so the dump spreads across the picture instead of one beige photo filling
    the sky, but a cell still gets a tile of roughly its own color however fine the grid is. The
    same tile is kept off neighbouring cells.
    """
    w, h = target.size
    rows = max(1, round(cols * h / w))
    small = np.asarray(target.convert("RGB").resize((cols, rows), Image.BOX))
    cells = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    tile_lab = np.stack([_lab_mean(t) for t in tiles]).astype(np.float64)
    even = max(1.0, len(cells) / len(tiles))
    uses = np.zeros(len(tiles))
    plan = np.full((rows, cols), -1)
    rng = np.random.default_rng(0)
    for c in rng.permutation(len(cells)):  # random order so penalties don't sweep top-to-bottom
        y, x = divmod(int(c), cols)
        cost = np.linalg.norm((tile_lab - cells[c]) * CHROMA, axis=1) + reuse_penalty * uses / even
        near = plan[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].ravel()
        cost[near[near >= 0]] += 30
        best = int(np.argmin(cost))
        plan[y, x] = best
        uses[best] += 1
    return plan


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


def mosaic_view(photo: str, target: Image.Image, ids: list[str], tiles: list[Image.Image], cols: int) -> dict:
    """The plan as the frontend reads it: which photo goes in each cell, and the color that cell should read as."""
    plan = plan_mosaic(target, tiles, cols=cols)
    rows, cols = plan.shape
    colors = np.asarray(target.resize((cols, rows))).reshape(-1, 3)
    return {"target": photo, "rows": int(rows), "cols": int(cols), "cells": [ids[i] for i in plan.ravel()],
            "colors": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in colors]}
