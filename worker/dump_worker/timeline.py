"""Group photos into moments by capture time and lay them out as a timeline."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np


def moments(times: list[datetime], gap: timedelta = timedelta(minutes=45)) -> list[int]:
    """Moment index per photo: a new moment starts whenever the gap to the previous shot exceeds `gap`."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    out = [0] * len(times)
    m = 0
    for prev, cur in zip([None] + order[:-1], order):
        if prev is not None and times[cur] - times[prev] > gap:
            m += 1
        out[cur] = m
    return out


def time_layout(times: list[datetime], moment_ids: list[int], col_w: float = 0.05, gap_cols: float = 1.5) -> np.ndarray:
    """Columns left to right in time order. Each moment is a block of columns filled top-down."""
    n = len(times)
    pos = np.zeros((n, 2))
    if n == 0:
        return pos
    rows = max(4, int(np.ceil(np.sqrt(n) * 0.6)))
    x = 0.0
    for m in sorted(set(moment_ids)):
        idx = sorted((i for i in range(n) if moment_ids[i] == m), key=lambda i: times[i])
        for k, i in enumerate(idx):
            pos[i] = (x + (k // rows) * col_w, (k % rows) * col_w)
        x += (int(np.ceil(len(idx) / rows)) + gap_cols) * col_w
    pos -= (pos.max(0) + pos.min(0)) / 2
    span = np.abs(pos).max() or 1.0
    return pos / span * 0.95
