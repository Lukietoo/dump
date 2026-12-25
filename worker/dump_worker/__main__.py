"""CLI.

  python -m dump_worker models                      # download face models into ./models
  python -m dump_worker run photos/ -o out/         # one dump; subfolders of photos/ = uploaders
  python -m dump_worker mosaic out/ <photo_id>      # render a mosaic of one photo from the rest
  python -m dump_worker export out/ ../web/public/demo --mosaic <photo_id>   # files for the GitHub Pages demo
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .faces import SFACE_URL, YUNET_URL


def cmd_models(args):
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    for url in (YUNET_URL, SFACE_URL):
        dst = d / Path(url).name
        if not dst.exists():
            print("downloading", dst.name)
            urllib.request.urlretrieve(url, dst)
    print("models in", d)


def cmd_run(args):
    from .embed import ClipEmbedder
    from .faces import FaceAnalyzer
    from .imageio import list_images
    from .pipeline import PhotoIn, process

    root = Path(args.photos)
    photos = []
    for p in list_images(root):
        rel = p.relative_to(root)
        photos.append(PhotoIn(p, uploader=rel.parts[0] if len(rel.parts) > 1 else "you"))
    faces = None if args.no_faces else FaceAnalyzer(args.models)
    process(photos, args.out, ClipEmbedder(), faces)


def cmd_mosaic(args):
    from .imageio import load_rgb
    from .mosaic import plan_mosaic, render_mosaic

    out = Path(args.out)
    data = json.loads((out / "layout.json").read_text())
    thumbs = {p["id"]: load_rgb(out / "thumbs" / f"{p['id']}.jpg") for p in data["photos"]}
    target = thumbs[args.photo_id]
    tiles = [im for pid, im in thumbs.items() if pid != args.photo_id] or [target]
    plan = plan_mosaic(target, tiles, cols=args.cols)
    img = render_mosaic(plan, tiles, target)
    dst = out / f"mosaic_{args.photo_id}.jpg"
    img.save(dst, quality=90)
    print("wrote", dst, img.size)


def cmd_export(args):
    from .embed import ClipEmbedder
    from .export import export_static

    found = export_static(args.out, args.dest, ClipEmbedder(), args.mosaic)
    print("wrote", args.dest, "- searches that find nothing:", [q for q, ids in found.items() if not ids] or "none")


def main():
    ap = argparse.ArgumentParser(prog="dump_worker")
    sub = ap.add_subparsers(required=True)
    m = sub.add_parser("models")
    m.add_argument("--dir", default="models")
    m.set_defaults(fn=cmd_models)
    r = sub.add_parser("run")
    r.add_argument("photos")
    r.add_argument("-o", "--out", required=True)
    r.add_argument("--models", default="models")
    r.add_argument("--no-faces", action="store_true")
    r.set_defaults(fn=cmd_run)
    z = sub.add_parser("mosaic")
    z.add_argument("out")
    z.add_argument("photo_id")
    z.add_argument("--cols", type=int, default=48)
    z.set_defaults(fn=cmd_mosaic)
    x = sub.add_parser("export")
    x.add_argument("out")
    x.add_argument("dest")
    x.add_argument("--mosaic", required=True, help="id of the photo the mosaic rebuilds")
    x.set_defaults(fn=cmd_export)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
