"""Dominant colors (k-means in LAB) and color-wheel placement."""
from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np
from PIL import Image


def dominant_colors(img: Image.Image, k: int = 5, side: int = 64) -> list[dict]:
    """Top-k colors by pixel share. Clustering runs in LAB so 'close' means perceptually close."""
    small = np.asarray(img.convert("RGB").resize((side, side), Image.BILINEAR))
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    k = min(k, len(np.unique(lab, axis=0)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=k) / len(labels)
    rgb = cv2.cvtColor(centers.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    out = [
        {"hex": "#%02x%02x%02x" % tuple(int(c) for c in rgb[i]), "rgb": [int(c) for c in rgb[i]], "share": round(float(shares[i]), 4)}
        for i in np.argsort(-shares)
    ]
    return out


def signature_color(colors: list[dict]) -> list[int]:
    """The color a photo 'reads as': the most saturated of its big colors, so grey skies don't win."""
    best, best_score = colors[0]["rgb"], -1.0
    for c in colors:
        _, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in c["rgb"]))
        score = c["share"] * (0.25 + s) * (0.3 + v)
        if score > best_score:
            best, best_score = c["rgb"], score
    return best


def wheel_position(rgb: list[int]) -> tuple[float, float]:
    """Hue -> angle, saturation -> radius. Greys sit near the middle."""
    h, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb))
    r = 0.15 + 0.85 * min(1.0, s * (0.4 + 0.6 * v) * 1.4)
    a = 2 * math.pi * h - math.pi / 2
    return r * math.cos(a), r * math.sin(a)


def color_layout(sig_colors: list[list[int]]) -> np.ndarray:
    """A sorted swatch grid: hue runs through the grid in reading order, greys collect at the end,
    so the whole dump reads as one gradient."""
    n = len(sig_colors)
    pos = np.zeros((n, 2))
    if n == 0:
        return pos
    keys = []
    for rgb in sig_colors:
        h, s_, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb))
        grey = s_ < 0.18 or v < 0.15
        # rotate the hue circle so the seam sits in magenta, a rare photo color
        keys.append((1 if grey else 0, v if grey else (h + 0.08) % 1.0, -v))
    order = sorted(range(n), key=lambda i: keys[i])
    cols = int(np.ceil(np.sqrt(n * 1.6)))
    for rank, i in enumerate(order):
        r, c = divmod(rank, cols)
        pos[i] = (c, -r)
    pos -= (pos.max(0) + pos.min(0)) / 2
    span = np.abs(pos).max() or 1.0
    return pos / span * 0.95
