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


def color_layout(sig_colors: list[list[int]], min_dist: float = 0.06, iters: int = 60) -> np.ndarray:
    """Wheel positions, then a few passes of pairwise repulsion so thumbnails don't stack."""
    pos = np.array([wheel_position(c) for c in sig_colors], np.float64).reshape(-1, 2)
    n = len(pos)
    # same color -> same spot; a tiny seeded jitter gives repulsion a direction to push
    pos += np.random.default_rng(0).normal(0, 1e-3, pos.shape)
    for _ in range(iters if n > 1 else 0):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6) + np.eye(n)
        push = np.clip(min_dist - dist, 0, None) / dist
        np.fill_diagonal(push, 0)
        pos += 0.5 * (d * push[..., None]).sum(1)
    span = np.abs(pos).max() if n else 1.0
    return pos / max(span, 1.0) * 0.95
