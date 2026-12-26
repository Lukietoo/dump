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


def time_layout(times: list[datetime], moment_ids: list[int], cell: float = 0.05) -> tuple[np.ndarray, float]:
    """A contact sheet: one band per moment, top to bottom in time order, photos left to right.

    Long moments wrap onto extra rows inside their band; bands are separated by a gap that holds
    the moment's label. Returns positions and the size of one photo's cell.
    """
    n = len(times)
    pos = np.zeros((n, 2))
    if n == 0:
        return pos, 1.0
    biggest = max(moment_ids.count(m) for m in set(moment_ids))
    if len(set(moment_ids)) == 1:
        biggest = int(np.ceil(np.sqrt(2 * n)))  # one moment: a block, not a thin strip
    cols = int(np.clip(biggest, 6, 30))  # one row per moment when it fits
    y = 0.0
    for m in sorted(set(moment_ids)):
        idx = sorted((i for i in range(n) if moment_ids[i] == m), key=lambda i: times[i])
        for k, i in enumerate(idx):
            pos[i] = ((k % cols) * cell, -(y + (k // cols) * cell))
        y += (int(np.ceil(len(idx) / cols)) + 0.9) * cell
    # anchor the sheet's left edge so every band starts at the same x
    pos[:, 0] -= pos[:, 0].max() / 2 - 0.12 * pos[:, 0].max()  # shifted right: labels sit on the left
    pos[:, 1] -= (pos[:, 1].max() + pos[:, 1].min()) / 2
    span = np.abs(pos).max() or cell
    return pos / span * 0.95, cell / span * 0.95


def tall_time_layout(times: list[datetime], moment_ids: list[int], aspect: float) -> tuple[np.ndarray, float]:
    """The contact sheet for a narrow screen: labels go above their band instead of beside it, and
    bands wrap at whatever width draws the photos biggest on a screen `aspect` wide per unit of height."""
    n = len(times)
    pos = np.zeros((n, 2))
    if n == 0:
        return pos, 1.0
    bands = [sorted((i for i in range(n) if moment_ids[i] == m), key=lambda i: times[i]) for m in sorted(set(moment_ids))]
    # in cells: a label keeps its size on screen while cells shrink as a dump grows, so it needs more of them
    label = 0.45 + 0.035 * np.sqrt(n)
    rows = lambda cols: [-(-len(b) // cols) for b in bands]  # noqa: E731
    cols = min(range(1, max(map(len, bands)) + 1), key=lambda c: max(c / aspect, sum(rows(c)) + label * len(bands)))
    y = 0.0
    for band, height in zip(bands, rows(cols)):
        for k, i in enumerate(band):
            pos[i] = (k % cols, -(y + k // cols))
        y += height + label
    pos -= (pos.max(0) + pos.min(0)) / 2
    scale = 1 / (np.abs(pos).max() + 0.5)
    return pos * scale, float(scale)
