"""Turn a folder of photos into one layout.json the frontend renders.

Per photo it computes a CLIP embedding, faces, capture time and dominant colors (cached by content
hash, so a new upload only pays for its own photos), then builds one 2D position per view
(similarity, people, time, color, uploader) plus auto-named regions and moments. The frontend
tweens thumbnails between these positions, so switching views is pure animation.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import color, layout, timeline
from .faces import Face, cluster_people, person_centroids
from .imageio import capture_time, load_rgb, save_large, save_thumbnail, to_bgr

VIEWS = ("similarity", "people", "time", "color", "uploader")


@dataclass
class PhotoIn:
    path: Path
    uploader: str = "you"
    pid: str | None = None  # content id, when the caller already knows it


BATCH = 32  # new photos decoded and embedded at a time, so a 500-photo upload fits in memory
UNSURE, NOBODY = -1, -2  # people islands for "a face we can't place" and "no face at all"


def photo_id(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _place(src: Path, dst: Path) -> None:
    """Put a cached file in the output without copying it when the disk allows hard links."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _features(p: PhotoIn, pid: str, cache: Path, face_analyzer):
    """Everything per photo that doesn't depend on the rest of the dump: (record, image, face embeddings)."""
    img = load_rgb(p.path, max_side=1280)
    save_thumbnail(img, cache / f"{pid}.jpg")
    save_large(img, cache / f"{pid}.large.jpg")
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


MIN_SUBJECT = 6  # photos of someone before we know what "a usual photo of them" looks like...
MIN_MOMENTS = 3  # ...and the moments they span (or all of them, if the dump has fewer): seen in one
#                  place only, their usual look is that place


def _minus_subject(x: np.ndarray, subject: list, moment_ids: list[int]) -> np.ndarray:
    """Each photo measured against the usual photo of the same subject (a person, or no one), so what's
    left is what is special about this shot: where it was taken."""
    x = x - x.mean(0)
    who, when = np.array(subject), np.array(moment_ids)
    need = min(MIN_MOMENTS, len(set(moment_ids)))  # photos sent in a chat lose their date and are all one moment
    for s in set(subject):
        m = who == s
        if m.sum() >= MIN_SUBJECT and len(set(when[m])) >= need:
            x[m] -= x[m].mean(0)
    return x


COLOR_SHARE = 0.15  # how much the light counts in Look, next to 1 for what the photo shows


def scene_features(emb: np.ndarray, records: list[dict], subject: list, moment_ids: list[int]) -> np.ndarray:
    """What a photo shows (setting + light), not who is in it.

    The CLIP vector minus the usual vector of whoever is in the photo carries the setting; mean LAB color
    carries the light (golden hour vs neon vs fog). Color helps a little and hurts a lot when it counts
    for more: two real beaches differ in color more than a beach and a lake do. How this was measured:
    docs/notes.md.
    """
    if len(emb) < 3:
        return emb
    z = _minus_subject(emb, subject, moment_ids)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    lab = []
    for r in records:
        rgb = np.array([c["rgb"] for c in r["colors"]], np.uint8).reshape(1, -1, 3)
        w = np.array([c["share"] for c in r["colors"]])
        px = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
        lab.append((px * w[:, None]).sum(0) / w.sum())
    lz = _minus_subject(np.array(lab), subject, moment_ids)
    lz /= lz.std(0) + 1e-6
    return np.hstack([z, lz * np.sqrt(COLOR_SHARE / 3)])


def tagger_for(embedder):
    """The tag vectors only depend on the model, so encode them once per embedder, not per re-sort."""
    if not hasattr(embedder, "text"):
        return None
    if getattr(embedder, "_tagger", None) is None:
        from .labels import Tagger

        embedder._tagger = Tagger(embedder)
    return embedder._tagger


def _fallback_name(idx: np.ndarray, records: list[dict], moment_ids: list[int], moments_out: list[dict]) -> str | None:
    """A name for a region whose setting is unclear: the moment most of it comes from, if that has a name."""
    if len(idx) < 3:  # "dinner faces" over a single face says less than the photo does
        return None
    faces = sum(1 for i in idx if records[i]["faces"]) >= 0.6 * len(idx)
    top, count = Counter(moment_ids[i] for i in idx).most_common(1)[0]
    moment = next(m["name"] for m in moments_out if m["id"] == top) if count >= len(idx) / 2 else None
    if not moment:
        return None
    return f"{moment} faces" if faces else f"more {moment}"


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
    todo: list[tuple[PhotoIn, str]] = []
    wanted: dict[str, PhotoIn] = {}
    for p in photos:
        pid = p.pid or photo_id(p.path)
        if pid in wanted:  # the same file uploaded twice
            continue
        wanted[pid] = p
        if not all((cache / f"{pid}{ext}").exists() for ext in (".npz", ".jpg", ".large.jpg", ".json")):
            todo.append((p, pid))
    unreadable: set[str] = set()
    for k in range(0, len(todo), BATCH):
        ready = []
        for p, pid in todo[k : k + BATCH]:
            try:
                ready.append((pid, *_features(p, pid, cache, face_analyzer)))
            except Exception as e:  # one broken file must not take everyone else's photos down with it
                unreadable.add(pid)
                log(f"skipped {p.path.name}: {type(e).__name__}: {e}")
        vecs = embedder.images([img for _, _, img, _ in ready]) if ready else []
        for (pid, rec, _, fe), v in zip(ready, vecs):
            np.savez(cache / f"{pid}.npz", clip=v, faces=fe)
            (cache / f"{pid}.json").write_text(json.dumps(rec))  # last: its presence marks the entry complete

    records, embs, face_embs = [], [], []
    for pid, p in sorted(wanted.items()):  # by content, so the result never depends on upload order
        if pid in unreadable:
            continue
        rec = json.loads((cache / f"{pid}.json").read_text())
        with np.load(cache / f"{pid}.npz") as z:
            embs.append(z["clip"])
            face_embs.append(z["faces"])
        _place(cache / f"{pid}.jpg", thumbs / f"{pid}.jpg")
        _place(cache / f"{pid}.large.jpg", out_dir / "large" / f"{pid}.jpg")
        records.append({**rec, "file": p.path.name, "uploader": p.uploader})
    n_new = len(todo) - len(unreadable)
    emb = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    log(f"features: {n_new} new, {len(records) - n_new} cached, {len(unreadable)} unreadable, {time.time() - t0:.1f}s")

    # ---- people ----------------------------------------------------------------------------
    all_faces, face_owner = [], []
    for i, (r, fe) in enumerate(zip(records, face_embs)):
        for k, (f, e) in enumerate(zip(r["faces"], fe)):
            all_faces.append(Face(box=f["box"], score=f["score"], embedding=e))
            face_owner.append((i, k))
    n_people = cluster_people(all_faces)
    for f, (i, k) in zip(all_faces, face_owner):
        records[i]["faces"][k]["person"] = f.person
    primary = []
    for r in records:
        known = [f for f in r["faces"] if f.get("person", -1) >= 0]
        primary.append(max(known, key=lambda f: f["box"][2] * f["box"][3])["person"] if known else -1)
    islands = [p if p >= 0 else UNSURE if r["faces"] else NOBODY for p, r in zip(primary, records)]
    people_keys = sorted(p for p in set(islands) if p >= 0) + [UNSURE, NOBODY]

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

    # ---- names: moments and regions, by what each has most of versus the whole dump -----------
    tagger = tagger_for(embedder) if records else None
    z = tagger.zscores(emb) if tagger else None
    raw = tagger.affinity(emb) if tagger else None
    moments_out = []
    for m in sorted(set(moment_ids)):
        idx = [i for i in range(len(records)) if moment_ids[i] == m]
        moments_out.append({
            "id": m, "start": min(times[i] for i in idx).isoformat(), "end": max(times[i] for i in idx).isoformat(),
            "count": len(idx),
            # with a single moment there is no "rest of the dump" to stand out from
            "name": tagger.name_group(z[idx], raw[idx]) if tagger and len(set(moment_ids)) > 1 else None,
        })

    # ---- Look: scene features -> named regions -> separated islands ----------------------------
    scene = scene_features(emb, records, islands, moment_ids)
    region_ids = layout.region_clusters(scene)
    names: dict[int, str | None] = {}
    if (region_ids >= 0).any():
        rids = sorted(set(region_ids.tolist()), key=lambda r: -int((region_ids == r).sum()))
        given = tagger.name_groups([(z[region_ids == r], raw[region_ids == r]) for r in rids]) if tagger else [None] * len(rids)
        by_name: dict[str, int] = {}
        for r, name in zip(rids, given):
            idx = np.where(region_ids == r)[0]
            name = name or _fallback_name(idx, records, moment_ids, moments_out)
            if name in by_name:  # two groups we can't tell apart in words are one group to the reader...
                region_ids[idx] = by_name[name]
                continue
            names[r] = name
            if name:  # ...but not two groups we have no words for
                by_name[name] = r
        places = {r for r, name in names.items() if name and name in given}
        for m in moments_out:  # a moment too mixed to name goes by the place most of it shows
            r, count = Counter(region_ids[i] for i in range(len(records)) if moment_ids[i] == m["id"]).most_common(1)[0]
            if not m["name"] and len(moments_out) > 1 and r in places and count >= m["count"] / 2:
                m["name"] = names[r]
        look_ids, look_xy = region_ids, layout.similarity_layout(scene)
    else:
        look_ids, look_xy = np.zeros(len(records), int), np.zeros((len(records), 2))  # too few to split up
    regions = [{"id": int(r), "name": nm, "count": int((region_ids == r).sum())} for r, nm in names.items()]

    # ---- where every photo goes in every view: once for a wide screen, once for a phone ---------
    uploaders = [r["uploader"] for r in records]
    signatures = [r["signature"] for r in records]
    # per view: positions, (label spots,) size of one photo's cell
    wide = {
        "similarity": layout.region_layout(look_xy, look_ids, scores),
        "people": layout.island_layout(islands, people_keys, scores),
        "time": timeline.time_layout(times, moment_ids),
        "color": color.color_layout(signatures),
        "uploader": layout.island_layout(uploaders, None, scores),
    }
    tall = {
        "similarity": layout.region_layout(look_xy, look_ids, scores, layout.TALL),
        "people": layout.island_layout(islands, people_keys, scores, layout.TALL),
        "time": timeline.tall_time_layout(times, moment_ids, layout.TALL),
        "color": color.color_layout(signatures, layout.TALL),
        "uploader": layout.island_layout(uploaders, None, scores, layout.TALL),
    }
    for suffix, views in (("", wide), ("_tall", tall)):
        for r in regions:
            r["center" + suffix] = views["similarity"][1][r["id"]]
        for m in moments_out:  # the label starts from the corner of the band's first photo
            band = views["time"][0][[i for i in range(len(records)) if moment_ids[i] == m["id"]]]
            m["center" + suffix] = [float(band[:, 0].min()), float(band[:, 1].max())]

    people = []
    for pid in range(n_people):
        cands = [(f, face_owner[k][0]) for k, f in enumerate(all_faces) if f.person == pid]
        f, owner = max(cands, key=lambda c: c[0].box[2] * c[0].box[3] * c[0].score)
        people.append({"id": pid, "name": f"Person {pid + 1}", "cover_photo": records[owner]["id"], "cover_box": f.box,
                       "count": primary.count(pid), "center": wide["people"][1].get(pid)})

    out_photos = []
    for i, r in enumerate(records):
        out_photos.append({
            **r,
            "faces": [{"box": f["box"], "score": round(f["score"], 3), "person": f.get("person", -1)} for f in r["faces"]],
            "person": primary[i], "moment": moment_ids[i], "region": int(region_ids[i]),
            "dup_group": int(groups[i]), "is_best": best[int(groups[i])] == i, "score": round(scores[i], 3),
            "pos": {v: [round(float(x), 4) for x in wide[v][0][i]] for v in VIEWS},
            "pos_tall": {v: [round(float(x), 4) for x in tall[v][0][i]] for v in VIEWS},
        })

    result = {
        "version": 4,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "views": list(VIEWS),
        # how big one photo can be drawn in each view without touching the next
        "cells": {v: wide[v][-1] for v in VIEWS},
        "cells_tall": {v: tall[v][-1] for v in VIEWS},
        "photos": out_photos,
        "people": people,
        "regions": regions,
        "uploaders": [{"name": u, "center": c, "count": sum(1 for r in records if r["uploader"] == u)}
                      for u, c in wide["uploader"][1].items()],
        "moments": moments_out,
        "stats": {"photos": len(records), "faces": len(all_faces), "people": n_people, "new": n_new, "unreadable": len(unreadable),
                  "duplicate_groups": int(len(set(groups.tolist()))), "seconds": round(time.time() - t0, 1)},
    }
    np.save(out_dir / "embeddings.npy", emb)
    np.save(out_dir / "people.npy", person_centroids(all_faces, n_people))
    (out_dir / "layout.json").write_text(json.dumps(result, indent=1))
    log(f"done in {result['stats']['seconds']}s: {result['stats']}")
    return result
