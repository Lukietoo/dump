"""Known answers for the browser version of the sort: web/tests/golden.json.

    python scripts/golden_for_web.py ../web/tests/golden.json

The browser version is written in TypeScript. Its tests feed it the inputs below and compare with what this
Python version answers. Run this again after changing layout.py, timeline.py, color.py or faces.py.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from dump_worker import color, faces, layout, timeline  # noqa: E402


def r(x):
    return np.round(np.asarray(x, float), 5).tolist()


def main(out: Path) -> None:
    rng = np.random.default_rng(7)
    start = datetime(2026, 7, 17, 17, 30)
    times, t = [], start
    for size in (5, 14, 41, 3, 1, 22):
        for _ in range(size):
            times.append(t)
            t += timedelta(seconds=int(rng.integers(20, 200)))
        t += timedelta(hours=3)
    order = rng.permutation(len(times))
    times = [times[i] for i in order]
    ids = timeline.moments(times)

    rgb = rng.integers(0, 256, (60, 3))
    rgb[:8] = rgb[:8].mean(1, keepdims=True)  # some greys
    swatches = [[{"rgb": c.tolist(), "share": s, "hex": ""} for c, s in zip(rng.integers(0, 256, (4, 3)), (0.5, 0.25, 0.15, 0.1))] for _ in range(12)]

    people = rng.normal(0, 1, (4, 32))
    who = np.array([0] * 12 + [1] * 7 + [2] * 5 + [3] * 2)  # the last one is seen too rarely to be a person
    vecs = people[who] + rng.normal(0, 0.55, (len(who), 32))
    vecs = np.vstack([vecs, rng.normal(0, 1, (4, 32))])  # and four strangers
    vecs = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float32)
    found = [faces.Face(box=[0, 0, 1, 1], score=1, embedding=v) for v in vecs]
    n_people = faces.cluster_people(found)

    wide, tall = timeline.time_layout(times, ids), timeline.tall_time_layout(times, ids, layout.TALL)
    data = {
        "times": [t.isoformat() for t in times],
        "moments": ids,
        "time": {"pos": r(wide[0]), "cell": wide[1]},
        "time_one": {"pos": r(timeline.time_layout(times, [0] * len(times))[0])},  # one moment, or photos without dates
        "time_tall": {"pos": r(tall[0]), "cell": tall[1]},
        "rgb": rgb.tolist(),
        "lab": r(cv2.cvtColor(rgb.astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)),
        "color": {"pos": r(color.color_layout(rgb.tolist())[0]), "cell": color.color_layout(rgb.tolist())[1]},
        "color_tall": {"pos": r(color.color_layout(rgb.tolist(), layout.TALL)[0])},
        "swatches": swatches,
        "signatures": [color.signature_color(s) for s in swatches],
        "discs": {str(n): r(layout.disc(n)) for n in (1, 2, 5, 9, 23, 60)},
        "faces": np.round(vecs, 6).tolist(),
        "people": [f.person for f in found],
        "n_people": n_people,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(out, round(out.stat().st_size / 1024), "KB;", n_people, "people", data["people"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
