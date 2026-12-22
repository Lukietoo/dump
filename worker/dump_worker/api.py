"""HTTP API for shared dumps. Run: uvicorn dump_worker.api:app --reload

Storage is the local disk for now (DUMP_DATA, default ./data); Supabase Storage + pgvector
replace it later without changing these routes.

  POST /dumps                           -> {"id"}
  POST /dumps/{id}/photos               multipart files[] + uploader; re-sorts in the background
  GET  /dumps/{id}/status               {"photos", "sorted", "processing", "version", "error"}
  GET  /dumps/{id}/layout               layout.json (404 until the first run finishes)
  POST /dumps/{id}/people/{person}      {"name"}: name someone; the name follows their face
  GET  /dumps/{id}/thumbs/{photo}.jpg   256 px square
  GET  /dumps/{id}/large/{photo}.jpg    1280 px, for carousel + lightbox
  GET  /dumps/{id}/search?q=...         CLIP text search -> [{"id", "score"}]
  GET  /dumps/{id}/carousel.zip?ids=    chosen photos as 1080 x 1350 slides, in order
  GET  /dumps/{id}/mosaic/{photo}/plan  which photo goes in each mosaic cell
  POST /dumps/{id}/mosaic/{photo}       renders and returns a mosaic jpg
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import threading
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from .imageio import IMAGE_EXTS, list_images, load_rgb, slide

DATA = Path(os.environ.get("DUMP_DATA", "data"))
MODELS = Path(os.environ.get("DUMP_MODELS", "models"))
SAFE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
SAME_FACE = 0.5  # a saved name goes to the person whose mean face is at least this close to it
log = logging.getLogger("uvicorn.error")

app = FastAPI(title="Dump worker")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("DUMP_CORS", "*").split(","), allow_methods=["*"], allow_headers=["*"])

_state = threading.Lock()  # guards the four below
_pending: set[str] = set()
_running: set[str] = set()
_seen: set[str] = set()  # dumps this process has sorted (or tried to)
_errors: dict[str, str] = {}
_work = threading.Lock()  # one sort at a time: the face detector and UMAP aren't thread-safe
_files = threading.RLock()  # held while a finished sort replaces the old one, and while reading it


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


def _number(f: Path) -> int:
    return int(f.read_text()) if f.exists() else 0


def _write(f: Path, data: str | bytes) -> None:
    """Write then rename, so nobody ever reads half a file."""
    tmp = f.with_name(f".{f.name}.{secrets.token_hex(4)}")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    tmp.replace(f)


# --- sorting ------------------------------------------------------------------------------------


def reprocess(dump_id: str) -> None:
    """Re-sort the whole dump. Uploads that land mid-run are covered by one follow-up run."""
    with _state:
        _pending.add(dump_id)
        _seen.add(dump_id)
        if dump_id in _running:
            return  # the running loop sees _pending before it stops: both happen under _state
        _running.add(dump_id)
    while True:
        with _state:
            if dump_id not in _pending:
                _running.discard(dump_id)
                return
            _pending.discard(dump_id)
        try:
            with _work:
                _sort(DATA / dump_id)
            _errors.pop(dump_id, None)
        except Exception as e:
            log.exception("sorting %s failed", dump_id)
            _errors[dump_id] = f"{type(e).__name__}: {e}"


def _sort(d: Path) -> None:
    from .pipeline import PhotoIn, process

    files = list_images(d / "uploads")
    photos = [PhotoIn(p, uploader=unquote(p.parent.name), pid=p.stem) for p in files]
    new, out = d / "out.tmp", d / "out"
    shutil.rmtree(new, ignore_errors=True)  # left over if the server was stopped mid-run
    process(photos, new, embedder(), face_analyzer(), cache_dir=d / "cache", log=log.info)
    with _files:
        old = d / "out.old"
        shutil.rmtree(old, ignore_errors=True)
        if out.exists():
            out.replace(old)
        new.replace(out)
        _apply_names(d)
        _write(d / "sorted", str(len(files)))
        _write(d / "version", str(_number(d / "version") + 1))
    shutil.rmtree(old, ignore_errors=True)


def _apply_names(d: Path) -> None:
    """Put saved names on the current people. Person numbers change between sorts, faces don't."""
    layout_file, names_file = d / "out" / "layout.json", d / "names.json"
    layout = json.loads(layout_file.read_text())
    for p in layout["people"]:
        p["name"], p["named"] = f"Person {p['id'] + 1}", False
    saved = json.loads(names_file.read_text()) if names_file.exists() else []
    faces = np.load(d / "out" / "people.npy")
    if saved and len(faces):
        sim = np.array([s["face"] for s in saved], np.float32) @ faces.T
        while sim.max() >= SAME_FACE:  # best match first, each name and each person used once
            s, p = np.unravel_index(int(sim.argmax()), sim.shape)
            layout["people"][p]["name"], layout["people"][p]["named"] = saved[s]["name"], True
            sim[s], sim[:, p] = -1, -1
    _write(layout_file, json.dumps(layout))


# --- routes -------------------------------------------------------------------------------------


@app.post("/dumps")
def create_dump():
    dump_id = secrets.token_urlsafe(8).replace("-", "a").replace("_", "b")
    (DATA / dump_id / "uploads").mkdir(parents=True)
    return {"id": dump_id}


def _uploader_dir(d: Path, name: str) -> Path:
    """One folder per person, named so any name (spaces, accents, dots) is a safe path."""
    name = " ".join(name.split())[:20] or "you"
    for sub in (d / "uploads").iterdir():  # "Alex" and "alex " are the same friend
        if sub.is_dir() and unquote(sub.name).casefold() == name.casefold():
            return sub
    sub = d / "uploads" / quote(name, safe="").replace(".", "%2E")
    sub.mkdir(exist_ok=True)
    return sub


@app.post("/dumps/{dump_id}/photos")
def upload(dump_id: str, background: BackgroundTasks, uploader: str = Form("you"), files: list[UploadFile] = File(...),
           taken: list[str] = Form([])):
    """`taken` (optional, one per file) is the browser's last-modified time as local ISO, used when a
    photo has no EXIF time: screenshots and photos saved from chats would otherwise all say "now"."""
    d = dump_dir(dump_id)
    dst = _uploader_dir(d, uploader)
    saved = 0
    for i, f in enumerate(files):
        ext = Path(f.filename or "").suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        data = f.file.read()
        path = dst / f"{hashlib.sha1(data).hexdigest()[:12]}{ext}"  # named by content: re-uploads don't pile up
        _write(path, data)
        try:
            when = datetime.fromisoformat(taken[i]).timestamp()
            os.utime(path, (when, when))
        except (IndexError, ValueError, OverflowError, OSError):
            pass
        saved += 1
    if saved:
        background.add_task(reprocess, dump_id)
    return {"saved": saved, "skipped": len(files) - saved, "uploader": unquote(dst.name)}


@app.get("/dumps/{dump_id}/status")
def status(dump_id: str):
    d = dump_dir(dump_id)
    photos, done = len(list_images(d / "uploads")), _number(d / "sorted")
    with _state:
        running = dump_id in _running
        resume = photos != done and dump_id not in _seen
        if resume:  # the server was restarted before it got to these photos
            _seen.add(dump_id)
    if resume:
        threading.Thread(target=reprocess, args=(dump_id,), daemon=True).start()
    return {"photos": photos, "sorted": done, "processing": running or resume, "version": _number(d / "version"),
            "error": _errors.get(dump_id)}


def _layout(dump_id: str) -> dict:
    f = dump_dir(dump_id) / "out" / "layout.json"
    with _files:
        if not f.exists():
            raise HTTPException(404, "not processed yet")
        return json.loads(f.read_text())


@app.get("/dumps/{dump_id}/layout")
def get_layout(dump_id: str):
    return _layout(dump_id)


@app.post("/dumps/{dump_id}/people/{person}")
def name_person(dump_id: str, person: int, name: str = Body(embed=True)):
    d = dump_dir(dump_id)
    name = " ".join(name.split())[:24]
    with _files:
        if not (d / "out" / "people.npy").exists():
            raise HTTPException(404, "not processed yet")
        faces = np.load(d / "out" / "people.npy")
        if not 0 <= person < len(faces):
            raise HTTPException(404, "no such person")
        names_file = d / "names.json"
        saved = json.loads(names_file.read_text()) if names_file.exists() else []
        saved = [s for s in saved if float(np.dot(s["face"], faces[person])) < SAME_FACE]
        if name:  # an empty name goes back to "Person N"
            saved.append({"name": name, "face": faces[person].tolist()})
        _write(names_file, json.dumps(saved))
        _apply_names(d)
        _write(d / "version", str(_number(d / "version") + 1))  # everyone else's page picks it up
    return {"name": name}


def _image(dump_id: str, photo: str, suffix: str) -> FileResponse:
    # served from the cache folder, whose files never change or move while a new sort is swapped in
    d = dump_dir(dump_id)
    f = d / "cache" / f"{photo}{suffix}"
    if not SAFE.match(photo) or not f.exists():
        raise HTTPException(404, "no such photo")
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/dumps/{dump_id}/thumbs/{photo}.jpg")
def thumb(dump_id: str, photo: str):
    return _image(dump_id, photo, ".jpg")


@app.get("/dumps/{dump_id}/large/{photo}.jpg")
def large(dump_id: str, photo: str):
    return _image(dump_id, photo, ".large.jpg")


@app.get("/dumps/{dump_id}/search")
def search(dump_id: str, q: str):
    from .embed import search as rank

    with _files:
        ids = [p["id"] for p in _layout(dump_id)["photos"]]
        vecs = np.load(DATA / dump_id / "out" / "embeddings.npy")
    return [{"id": ids[i], "score": round(s, 4)} for i, s in rank(embedder().text(q), vecs)]


@app.get("/dumps/{dump_id}/carousel.zip")
def carousel_zip(dump_id: str, ids: str):
    d = dump_dir(dump_id)
    originals = {p.stem: p for p in list_images(d / "uploads")}
    want = ids.split(",")[:20]
    if not want or any(i not in originals for i in want):
        raise HTTPException(404, "no such photo")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, i in enumerate(want, 1):
            jpg = io.BytesIO()
            slide(load_rgb(originals[i])).save(jpg, "JPEG", quality=92)
            z.writestr(f"dump-{k:02d}.jpg", jpg.getvalue())
    return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="dump-carousel.zip"'})


def _mosaic(dump_id: str, photo: str, cols: int):
    """(target thumbnail, tile ids, tiles, plan) for a mosaic of one photo out of all the others."""
    from .mosaic import plan_mosaic

    ids = [p["id"] for p in _layout(dump_id)["photos"]]
    if photo not in ids:
        raise HTTPException(404, "no such photo")
    cache = DATA / dump_id / "cache"
    others = [i for i in ids if i != photo] or [photo]
    target = load_rgb(cache / f"{photo}.jpg")
    tiles = [load_rgb(cache / f"{i}.jpg") for i in others]
    return target, others, tiles, plan_mosaic(target, tiles, cols=max(8, min(cols, 96)))


@app.get("/dumps/{dump_id}/mosaic/{photo}/plan")
def mosaic_plan(dump_id: str, photo: str, cols: int = 40):
    """Which photo goes in each mosaic cell, so the frontend can fly tiles into place."""
    target, ids, _, plan = _mosaic(dump_id, photo, cols)
    rows, ncols = plan.shape
    cell_rgb = np.asarray(target.resize((ncols, rows))).reshape(-1, 3)
    return {"target": photo, "rows": int(rows), "cols": int(ncols), "cells": [ids[i] for i in plan.ravel()],
            "colors": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in cell_rgb]}


@app.post("/dumps/{dump_id}/mosaic/{photo}")
def make_mosaic(dump_id: str, photo: str, cols: int = 48):
    from .mosaic import render_mosaic

    target, _, tiles, plan = _mosaic(dump_id, photo, cols)
    buf = io.BytesIO()
    render_mosaic(plan, tiles, target).save(buf, "JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")
