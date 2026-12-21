"""Turn a folder of photos into one layout.json the map renders.

Per photo it computes a CLIP embedding, faces, capture time and dominant colors, then builds one
2D position per view (similarity, people, time, color, uploader). The frontend tweens each
thumbnail between these positions, so switching views is pure animation.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import color, layout, timeline
from .imageio import capture_time, load_rgb, save_thumbnail, to_bgr

VIEWS = ("similarity", "people", "time", "color", "uploader")


@dataclass
class PhotoIn:
    path: Path
    uploader: str = "you"


def photo_id(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def process(photos: list[PhotoIn], out_dir: str | Path, embedder, face_analyzer=None, dup_threshold: float = 0.92, log=print) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "thumbs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    imgs, records, all_faces, face_owner = [], [], [], []
    for p in photos:
        img = load_rgb(p.path, max_side=1024)
        pid = photo_id(p.path)
        save_thumbnail(img, out_dir / "thumbs" / f"{pid}.jpg")
        when, from_exif = capture_time(p.path)
        bgr = to_bgr(img)
        faces = face_analyzer.analyze(bgr) if face_analyzer else []
        for f in faces:
            all_faces.append(f)
            face_owner.append(len(records))
        colors = color.dominant_colors(img)
        records.append(
            {
                "id": pid,
                "file": p.path.name,
                "uploader": p.uploader,
                "width": img.width,
                "height": img.height,
                "time": when.isoformat(),
                "time_from_exif": from_exif,
                "colors": colors,
                "signature": color.signature_color(colors),
                "sharpness": sharpness(bgr),
                "faces": faces,
            }
        )
        imgs.append(img)
    log(f"decoded {len(records)} photos, {len(all_faces)} faces in {time.time() - t0:.1f}s")

    emb = embedder.images(imgs)
    log(f"embedded in {time.time() - t0:.1f}s")

    n_people = 0
    if face_analyzer:
        from .faces import cluster_people

        n_people = cluster_people(all_faces)

    # duplicate groups; the sharpest shot (bonus for faces) represents each group
    groups = layout.duplicate_groups(emb, dup_threshold)
    best: dict[int, int] = {}
    for i, r in enumerate(records):
        score = np.log1p(r["sharpness"]) + 0.5 * len(r["faces"])
        r["_score"] = score
        g = int(groups[i])
        if g not in best or score > records[best[g]]["_score"]:
            best[g] = i

    # people: a photo goes to the island of its largest recognized face
    primary = []
    for r in records:
        known = [f for f in r["faces"] if f.person >= 0]
        primary.append(max(known, key=lambda f: f.box[2] * f.box[3]).person if known else -1)
    people_keys = sorted({p for p in primary if p >= 0}) + ([-1] if -1 in primary else [])

    times = [datetime.fromisoformat(r["time"]) for r in records]
    moment_ids = timeline.moments(times)

    pos = {
        "similarity": layout.similarity_layout(emb),
        "people": layout.island_layout(primary, order=people_keys)[0],
        "time": timeline.time_layout(times, moment_ids),
        "color": color.color_layout([r["signature"] for r in records]),
    }
    uploaders = [r["uploader"] for r in records]
    pos["uploader"], uploader_centers = layout.island_layout(uploaders)
    _, people_centers = layout.island_layout(primary, order=people_keys)

    # one cover face per person: the largest, highest-scoring face
    people = []
    for pid in range(n_people):
        cands = [(f, face_owner[k]) for k, f in enumerate(all_faces) if f.person == pid]
        f, owner = max(cands, key=lambda c: c[0].box[2] * c[0].box[3] * c[0].score)
        people.append(
            {"id": pid, "name": f"Person {pid + 1}", "cover_photo": records[owner]["id"], "cover_box": f.box,
             "count": sum(1 for p in primary if p == pid), "center": people_centers.get(pid)}
        )

    out_photos = []
    for i, r in enumerate(records):
        out_photos.append(
            {
                **{k: v for k, v in r.items() if not k.startswith("_") and k != "faces"},
                "faces": [{"box": f.box, "score": round(f.score, 3), "person": f.person} for f in r["faces"]],
                "person": primary[i],
                "moment": moment_ids[i],
                "dup_group": int(groups[i]),
                "is_best": best[int(groups[i])] == i,
                "pos": {v: [round(float(x), 4) for x in pos[v][i]] for v in VIEWS},
            }
        )

    result = {
        "version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "views": list(VIEWS),
        "photos": out_photos,
        "people": people,
        "uploaders": [{"name": u, "center": c} for u, c in uploader_centers.items()],
        "moments": [
            {"id": m, "start": min(times[i] for i in range(len(times)) if moment_ids[i] == m).isoformat(),
             "count": moment_ids.count(m)}
            for m in sorted(set(moment_ids))
        ],
        "stats": {"photos": len(records), "faces": len(all_faces), "people": n_people,
                  "duplicate_groups": int(len(set(groups.tolist()))), "seconds": round(time.time() - t0, 1)},
    }
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "layout.json").write_text(json.dumps(result, indent=1))
    log(f"done in {result['stats']['seconds']}s: {result['stats']}")
    return result
