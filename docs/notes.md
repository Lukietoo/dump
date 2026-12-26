# Dump notes

How the sorting works. Start with the [README](../README.md).

Every photo lands on one live map, and the map re-sorts the same photos by:

- **Look**: k-means on the CLIP vectors, plus a little color, and each group is an island named for what it has most of out of ~120 kinds of places ("beach", "string lights"). Each photo is compared with the usual photo of the same person, so a group is a place, not a face. UMAP decides which islands sit near each other. A group with no clear match gets a plainer name instead of a guess.
- **People**: face detection (YuNet) + face embeddings (SFace), clustered into one island per person. Click a name to change it: it follows the face through later uploads. Faces that match nobody go to "not sure who".
- **Time**: EXIF capture time, split into moments wherever there's a gap of 45+ minutes.
- **Color**: dominant colors via k-means in LAB, sorted into one gradient.
- **Who shot it**: one island per uploader, tinted.

The same photos also show as a **gallery**, a **carousel** (the best 10 shots, no near-duplicates, swap any slide, save as 1080 x 1350 JPEGs) and a **mosaic** (one photo rebuilt out of all the others).

Text search ("sunset over the ocean") runs CLIP text embeddings against the dump, and says so when nothing matches. iPhone HEIC photos work, and a file that can't be read is skipped instead of holding up everyone else.

## How well Look works

Score: adjusted Rand index against the true places, where 1 is a perfect match and 0 is chance.

| Photos | Before Dec 26 | Now |
|---|---|---|
| Real photos, 48 made-up trips of 8 places each (SUN397) | 0.32 | 0.82 |
| AI demo dump, 170 photos | 0.64 | 0.89 |
| Older AI demo dump, 192 photos | 0.70 | 0.84 |

The old version scored color as high as content. That was tuned on AI photos, where every scene has its own palette, and it fell apart on real ones. The real photos have no recurring people in them, so photos of actual friends on an actual trip are still untested. Repeat the first row with `worker/scripts/measure_look.py`.

## Layout

```
worker/     Python: pipeline + FastAPI (dump_worker/)
web/        Next.js + three.js map (one instanced mesh, GPU-tweened)
notebooks/  Colab notebook that generates the AI demo dump
demo/       films the 30-second demo loop, frame by frame
```

## The hosted demo

GitHub Pages only serves files, so the demo is a dump sorted ahead of time. `python -m dump_worker export` saves the layout, the photos, one mosaic and about 50 searches, and `npm run build:demo` builds the same site to read those files instead of asking the worker. Uploading and saving slides are left out, and names you give people last until you leave the page.

`demo/publish_pages.sh` builds it and pushes it to the `gh-pages` branch, which is also where its photos are kept.

## Demo data

The demo dump is AI-generated (no real people): `notebooks/generate_demo_dump.ipynb` makes ~230 photos of a fake weekend trip with 5 made-up friends on a Colab GPU, using RealVisXL Lightning + IP-Adapter FaceID to keep each face the same across shots. IP-Adapter FaceID and InsightFace weights are for non-commercial research use.

Without a GPU, `worker/scripts/cpu_demo_set.py` makes a rougher set with SD-Turbo on a CPU. The demo video uses that one, with the odd malformed photo taken out by hand.
