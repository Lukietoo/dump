"""Turn a folder of photos into one layout.json the frontend renders.

Per photo it computes a CLIP embedding, faces, capture time and dominant colors (cached by content
hash, so a new upload only pays for its own photos), then builds one 2D position per view
(similarity, people, time, color, uploader) plus auto-named regions and moments. The frontend
tweens thumbnails between these positions, so switching views is pure animation.
"""
from __future__ import annotations

from collections import Counter

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import color, layout, timeline
from .faces import Face
from .imageio import capture_time, load_rgb, save_large, save_thumbnail, to_bgr

VIEWS = ("similarity", "people", "time", "color", "uploader")


@dataclass
class PhotoIn:
    path: Path
    uploader: str = "you"


WEAK_TAG_Z = 1.1  # below this, a region's best scene tag is mostly noise (seen: 0.8 vs 1.46+ for real scenes)

def photo_id(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _features(p: PhotoIn, pid: str, thumbs: Path, face_analyzer):
    """Everything per photo that doesn't depend on the rest of the dump: (record, image, face embeddings)."""
    img = load_rgb(p.path, max_side=1280)
    save_thumbnail(img, thumbs / f"{pid}.jpg")
    save_large(img, thumbs.parent / "large" / f"{pid}.jpg")
    when, from_exif = capture_time(p.path)
    bgr = to_bgr(img)
    faces = face_analyzer.analyze(bgr) if face_analyzer else []
    colors = color.dominant_colors(img)
    rec = {
        "id": pid, "file": p.path.name, "width": img.width, "height": img.height,
        "time": when.isoformat(), "time_from_exif": from_exif, "colors": colors,
        "signature": color.signature_color(colors), "sharpness": sharpness(bgr),
        "faces": [{"box": f.box, "score": f.score} for f in faces],
    }
    fe = np.stack([f.embedding for f in faces]) if faces else np.zeros((0, 128), np.float32)
    return rec, img, fe


def scene_features(emb: np.ndarray, records: list[dict], tagger) -> np.ndarray:
    """What a photo shows (setting + light), not who is in it.

    Tag z-scores carry the setting; mean LAB color carries the light (golden hour vs neon vs fog).
    Color gets about half the total variance. Measured on the 192-photo demo set (8 true scenes): k-means
    agreement with the scenes (adjusted Rand) goes from 0.09 on raw CLIP vectors to about 0.55.
    """
    if tagger is None or len(emb) < 3:
        return emb
    z = tagger.zscores(emb)
    lab = []
    for r in records:
        rgb = np.array([c["rgb"] for c in r["colors"]], np.uint8).reshape(1, -1, 3)
        w = np.array([c["share"] for c in r["colors"]])
        px = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
        lab.append((px * w[:, None]).sum(0) / w.sum())
    lab = np.array(lab)
    lz = (lab - lab.mean(0)) / (lab.std(0) + 1e-6)
    return np.hstack([z, lz * np.sqrt(z.shape[1] / 3)])


def process(photos: list[PhotoIn], out_dir: str | Path, embedder, face_analyzer=None, dup_threshold: float = 0.92,
            cache_dir: str | Path | None = None, log=print) -> dict:
    out_dir = Path(out_dir)
    thumbs = out_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    (out_dir / "large").mkdir(exist_ok=True)
    cache = Path(cache_dir) if cache_dir else out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- per-photo features, cached by content hash ---------------------------------------
    records, embs, face_embs = [], [], []
    todo: list[tuple[int, object]] = []
    seen: set[str] = set()
    for p in photos:
        pid = photo_id(p.path)
        if pid in seen:  # the same file uploaded twice
            continue
        seen.add(pid)
        meta, arr, jpg = cache / f"{pid}.json", cache / f"{pid}.npz", cache / f"{pid}.jpg"
        if meta.exists() and arr.exists() and jpg.exists():
            rec = json.loads(meta.read_text())
            z = np.load(arr)
            embs.append(z["clip"])
            face_embs.append(z["faces"])
            (thumbs / f"{pid}.jpg").write_bytes(jpg.read_bytes())
            big = cache / f"{pid}.large.jpg"
            if big.exists():
                (out_dir / "large" / f"{pid}.jpg").write_bytes(big.read_bytes())
        else:
            rec, img, fe = _features(p, pid, thumbs, face_analyzer)
            embs.append(None)
            face_embs.append(fe)
            todo.append((len(records), img))
        rec["uploader"] = p.uploader
        records.append(rec)
    if todo:
        new = embedder.images([img for _, img in todo])
        for (i, _), v in zip(todo, new):
            embs[i] = v
            r = records[i]
            (cache / f"{r['id']}.json").write_text(json.dumps({k: x for k, x in r.items() if k != "uploader"}))
            np.savez(cache / f"{r['id']}.npz", clip=v, faces=face_embs[i])
            (cache / f"{r['id']}.jpg").write_bytes((thumbs / f"{r['id']}.jpg").read_bytes())
            (cache / f"{r['id']}.large.jpg").write_bytes((out_dir / "large" / f"{r['id']}.jpg").read_bytes())
    emb = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    log(f"features: {len(todo)} new, {len(records) - len(todo)} cached, {time.time() - t0:.1f}s")

    # ---- people ----------------------------------------------------------------------------
    all_faces, face_owner = [], []
    for i, (r, fe) in enumerate(zip(records, face_embs)):
        for k, (f, e) in enumerate(zip(r["faces"], fe)):
            all_faces.append(Face(box=f["box"], score=f["score"], embedding=e))
            face_owner.append((i, k))
    n_people = 0
    if all_faces:
        from .faces import cluster_people

        n_people = cluster_people(all_faces)
    for f, (i, k) in zip(all_faces, face_owner):
        records[i]["faces"][k]["person"] = f.person
    primary = []
    for r in records:
        known = [f for f in r["faces"] if f.get("person", -1) >= 0]
        primary.append(max(known, key=lambda f: f["box"][2] * f["box"][3])["person"] if known else -1)
    people_keys = sorted({p for p in primary if p >= 0}) + ([-1] if -1 in primary else [])

    # ---- duplicates: the sharpest shot (bonus for faces) represents each group ----------------
    groups = layout.duplicate_groups(emb, dup_threshold)
    best: dict[int, int] = {}
    scores = [float(np.log1p(r["sharpness"]) + 0.5 * len(r["faces"])) for r in records]
    for i in range(len(records)):
        g = int(groups[i])
        if g not in best or scores[i] > scores[best[g]]:
            best[g] = i

    # ---- layouts -------------------------------------------------------------------------
    times = [datetime.fromisoformat(r["time"]) for r in records]
    moment_ids = timeline.moments(times)
    people_pos, people_centers = layout.island_layout(primary, order=people_keys)
    uploader_pos, uploader_centers = layout.island_layout([r["uploader"] for r in records])
    # ---- Look: scene features, separated named islands --------------------------------------
    tagger = None
    if hasattr(embedder, "text") and records:
        from .labels import Tagger

        tagger = Tagger(embedder)
    scene = scene_features(emb, records, tagger)
    region_ids = layout.region_clusters(scene)
    anchor = layout.similarity_layout(scene)
    if (region_ids >= 0).any():
        look, region_tops = layout.region_layout(anchor, region_ids, scores)
    else:
        look, region_tops = anchor, {}

    pos = {
        "similarity": look,
        "people": people_pos,
        "time": timeline.time_layout(times, moment_ids),
        "color": color.color_layout([r["signature"] for r in records]),
        "uploader": uploader_pos,
    }

    # ---- names: regions and moments, by what each over-indexes on versus the whole dump -------
    z = tagger.zscores(emb) if tagger else None
    moments_out = []
    for m in sorted(set(moment_ids)):
        idx = [i for i in range(len(records)) if moment_ids[i] == m]
        pts = pos["time"][idx]
        moments_out.append({
            "id": m, "start": min(times[i] for i in idx).isoformat(), "end": max(times[i] for i in idx).isoformat(),
            "count": len(idx), "name": tagger.name_group(z[idx]) if tagger and len(moment_ids) > 1 and len(set(moment_ids)) > 1 else None,
            # label sits left of the band's first row
            "center": [float(pts[:, 0].min()), float(pts[:, 1].max())], "anchor": "right",
        })

    rids = sorted(set(region_ids.tolist()) - {-1}, key=lambda r: -int((region_ids == r).sum()))
    names = tagger.name_groups([z[region_ids == r] for r in rids]) if tagger and rids else [f"group {r + 1}" for r in rids]
    mom_name = {m["id"]: m["name"] for m in moments_out}
    for k, r in enumerate(rids):
        idx = np.where(region_ids == r)[0]
        # A group with no strong setting (close-up faces, say) gets a weak, often wrong tag.
        # Name it after the moment most of it comes from instead.
        if tagger and z[idx].mean(0)[tagger.tags.index(names[k])] < WEAK_TAG_Z:
            top, cnt = Counter(moment_ids[i] for i in idx).most_common(1)[0]
            base = mom_name.get(top) if cnt >= len(idx) / 2 else None
            names[k] = f"{base} close-ups" if base else "close-ups"
    regions = [
        {"id": int(r), "name": nm, "count": int((region_ids == r).sum()), "center": region_tops[r]}
        for r, nm in zip(rids, names)
    ]
    people = []
    for pid in range(n_people):
        cands = [(f, face_owner[k][0]) for k, f in enumerate(all_faces) if f.person == pid]
        f, owner = max(cands, key=lambda c: c[0].box[2] * c[0].box[3] * c[0].score)
        people.append({"id": pid, "name": f"Person {pid + 1}", "cover_photo": records[owner]["id"], "cover_box": f.box,
                       "count": sum(1 for p in primary if p == pid), "center": people_centers.get(pid)})

    out_photos = []
    for i, r in enumerate(records):
        out_photos.append({
            **r,
            "faces": [{"box": f["box"], "score": round(f["score"], 3), "person": f.get("person", -1)} for f in r["faces"]],
            "person": primary[i], "moment": moment_ids[i], "region": int(region_ids[i]),
            "dup_group": int(groups[i]), "is_best": best[int(groups[i])] == i, "score": round(scores[i], 3),
            "pos": {v: [round(float(x), 4) for x in pos[v][i]] for v in VIEWS},
        })

    result = {
        "version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "views": list(VIEWS),
        "photos": out_photos,
        "people": people,
        "regions": regions,
        "uploaders": [{"name": u, "center": c, "count": sum(1 for r in records if r["uploader"] == u)}
                      for u, c in uploader_centers.items()],
        "moments": moments_out,
        "stats": {"photos": len(records), "faces": len(all_faces), "people": n_people, "new": len(todo),
                  "duplicate_groups": int(len(set(groups.tolist()))), "seconds": round(time.time() - t0, 1)},
    }
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "layout.json").write_text(json.dumps(result, indent=1))
    log(f"done in {result['stats']['seconds']}s: {result['stats']}")
    return result
