"""HTTP API for shared dumps. Run: uvicorn dump_worker.api:app --reload

Storage is the local disk for now (DUMP_DATA, default ./data); Supabase Storage + pgvector
replace it later without changing these routes.

  POST /dumps                         -> {"id"}
  POST /dumps/{id}/photos             multipart files[] + uploader; re-sorts in the background
  GET  /dumps/{id}/layout             layout.json (404 until the first run finishes)
  GET  /dumps/{id}/status             {"photos", "processing", "version"}
  GET  /dumps/{id}/thumbs/{photo}.jpg   256 px square
  GET  /dumps/{id}/large/{photo}.jpg    1280 px, for carousel + lightbox
  GET  /dumps/{id}/search?q=...       CLIP text search -> [{"id", "score"}]
  POST /dumps/{id}/mosaic/{photo}     renders and returns a mosaic jpg
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .imageio import IMAGE_EXTS, list_images, load_rgb

DATA = Path(os.environ.get("DUMP_DATA", "data"))
MODELS = Path(os.environ.get("DUMP_MODELS", "models"))
SAFE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

app = FastAPI(title="Dump worker")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("DUMP_CORS", "*").split(","), allow_methods=["*"], allow_headers=["*"])

_locks: dict[str, threading.Lock] = {}
_pending: dict[str, bool] = {}


@lru_cache(maxsize=1)
def embedder():
    from .embed import ClipEmbedder

    return ClipEmbedder()


@lru_cache(maxsize=1)
def face_analyzer():
    from .faces import FaceAnalyzer

    return FaceAnalyzer(MODELS)


def dump_dir(dump_id: str) -> Path:
    if not SAFE.match(dump_id) or not (DATA / dump_id).is_dir():
        raise HTTPException(404, "no such dump")
    return DATA / dump_id


def reprocess(dump_id: str) -> None:
    """Re-sort the whole dump. A run that arrives mid-run is coalesced into one follow-up run."""
    from .pipeline import PhotoIn, process

    lock = _locks.setdefault(dump_id, threading.Lock())
    _pending[dump_id] = True
    if not lock.acquire(blocking=False):
        return
    try:
        while _pending.pop(dump_id, False):
            d = DATA / dump_id
            photos = [PhotoIn(p, uploader=p.parent.name) for p in list_images(d / "uploads")]
            process(photos, d / "out.tmp", embedder(), face_analyzer(), cache_dir=d / "cache")
            if (d / "out").exists():
                _swap(d / "out.tmp", d / "out")
            else:
                (d / "out.tmp").replace(d / "out")
            version = int((d / "version").read_text()) if (d / "version").exists() else 0
            (d / "version").write_text(str(version + 1))
    finally:
        lock.release()


def _swap(new: Path, old: Path) -> None:
    trash = old.with_suffix(".old")
    old.replace(trash)
    new.replace(old)
    for p in sorted(trash.rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    trash.rmdir()


@app.post("/dumps")
def create_dump():
    dump_id = secrets.token_urlsafe(8).replace("-", "a").replace("_", "b")
    (DATA / dump_id / "uploads").mkdir(parents=True)
    return {"id": dump_id}


@app.post("/dumps/{dump_id}/photos")
async def upload(dump_id: str, background: BackgroundTasks, uploader: str = Form("you"), files: list[UploadFile] = File(...)):
    d = dump_dir(dump_id)
    who = re.sub(r"[^A-Za-z0-9_-]", "", uploader)[:24] or "you"
    dst = d / "uploads" / who
    dst.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        (dst / f"{secrets.token_hex(6)}{ext}").write_bytes(await f.read())
        saved += 1
    if saved:
        background.add_task(reprocess, dump_id)
    return {"saved": saved, "uploader": who}


@app.get("/dumps/{dump_id}/status")
def status(dump_id: str):
    d = dump_dir(dump_id)
    lock = _locks.get(dump_id)
    return {
        "photos": len(list_images(d / "uploads")),
        "processing": bool(lock and lock.locked()),
        "version": int((d / "version").read_text()) if (d / "version").exists() else 0,
    }


@app.get("/dumps/{dump_id}/layout")
def get_layout(dump_id: str):
    f = dump_dir(dump_id) / "out" / "layout.json"
    if not f.exists():
        raise HTTPException(404, "not processed yet")
    return json.loads(f.read_text())


@app.get("/dumps/{dump_id}/thumbs/{photo}.jpg")
def thumb(dump_id: str, photo: str):
    if not SAFE.match(photo):
        raise HTTPException(404)
    f = dump_dir(dump_id) / "out" / "thumbs" / f"{photo}.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/dumps/{dump_id}/large/{photo}.jpg")
def large(dump_id: str, photo: str):
    if not SAFE.match(photo):
        raise HTTPException(404)
    f = dump_dir(dump_id) / "out" / "large" / f"{photo}.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/dumps/{dump_id}/search")
def search(dump_id: str, q: str, k: int = 24):
    from .embed import search as rank

    out = dump_dir(dump_id) / "out"
    if not (out / "embeddings.npy").exists():
        raise HTTPException(404, "not processed yet")
    ids = [p["id"] for p in json.loads((out / "layout.json").read_text())["photos"]]
    hits = rank(embedder().text(q), np.load(out / "embeddings.npy"), top_k=min(k, 100))
    return [{"id": ids[i], "score": round(s, 4)} for i, s in hits]


@app.get("/dumps/{dump_id}/mosaic/{photo}/plan")
def mosaic_plan(dump_id: str, photo: str, cols: int = 40):
    """Which photo goes in each mosaic cell, so the frontend can fly tiles into place."""
    from .mosaic import plan_mosaic

    if not SAFE.match(photo):
        raise HTTPException(404)
    out = dump_dir(dump_id) / "out"
    thumbs = {p.stem: p for p in (out / "thumbs").glob("*.jpg")}
    if photo not in thumbs:
        raise HTTPException(404, "no such photo")
    ids = [k for k in thumbs if k != photo] or [photo]
    target = load_rgb(thumbs[photo])
    plan = plan_mosaic(target, [load_rgb(thumbs[k]) for k in ids], cols=max(8, min(cols, 96)))
    rows, ncols = plan.shape
    cell_rgb = np.asarray(target.resize((ncols, rows))).reshape(-1, 3)
    return {"target": photo, "rows": int(rows), "cols": int(ncols), "cells": [ids[i] for i in plan.ravel()],
            "colors": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in cell_rgb]}


@app.post("/dumps/{dump_id}/mosaic/{photo}")
def make_mosaic(dump_id: str, photo: str, cols: int = 48):
    from .mosaic import plan_mosaic, render_mosaic

    if not SAFE.match(photo):
        raise HTTPException(404)
    out = dump_dir(dump_id) / "out"
    thumbs = {p.stem: p for p in (out / "thumbs").glob("*.jpg")}
    if photo not in thumbs:
        raise HTTPException(404, "no such photo")
    target = load_rgb(thumbs[photo])
    tiles = [load_rgb(p) for k, p in thumbs.items() if k != photo] or [target]
    plan = plan_mosaic(target, tiles, cols=max(8, min(cols, 96)))
    dst = out / f"mosaic_{photo}.jpg"
    render_mosaic(plan, tiles, target).save(dst, quality=90)
    return FileResponse(dst, media_type="image/jpeg")
