# Dump notes

How the sorting works. Start with the [README](../README.md).

Every photo lands on one live map, and the map re-sorts the same photos by:

- **Look**: k-means on the CLIP vectors, plus a little color, and each group is an island named for what it has most of out of ~120 kinds of places ("beach", "string lights"). Each photo is compared with the usual photo of the same person, so a group is a place, not a face. UMAP decides which islands sit near each other. A group with no clear match is named after its moment ("more beach"), or gets no name instead of a guess.
- **People**: face detection (YuNet) + face embeddings (SFace), clustered into one island per person. Click a name to change it: it follows the face through later uploads. Faces that match nobody go to "not sure who".
- **Time**: EXIF capture time (or the file's own date if there is none), split into moments wherever there's a gap of 45+ minutes.
- **Color**: dominant colors via k-means in LAB, sorted into one gradient.
- **Who shot it**: one island per uploader, tinted.

The same photos also show as a **gallery**, a **carousel** (the best 10 shots, no near-duplicates, swap any slide, save as 1080 x 1350 JPEGs) and a **mosaic** (one photo rebuilt out of all the others).

Text search ("sunset over the ocean") runs CLIP text embeddings against the dump, and says so when nothing matches. iPhone HEIC photos work, and a file that can't be read is skipped instead of holding up everyone else.

## How well Look works

Score: adjusted Rand index against the true places, where 1 is a perfect match and 0 is chance.

| Photos | Before Dec 26 | Now |
|---|---|---|
| Real photos, 48 made-up trips of 8 places each (SUN397) | 0.32 | 0.82 |
| AI demo dump, 170 photos | 0.76 | 0.96 |
| Older AI demo dump, 192 photos | 0.68 | 0.77 |

The old version scored color as high as content. That was tuned on AI photos, where every scene has its own palette, and it fell apart on real ones. The real photos have no recurring people in them, so photos of actual friends on an actual trip are still untested. Repeat the first row with `worker/scripts/measure_look.py`.

Small sets and photos without dates had their own two bugs, fixed after that:

| Photos | Before | Now |
|---|---|---|
| Real photos, 48 small sets with 2 to 4 of each of 8 places | 0.35 | 0.76 |
| 170 demo photos with their dates removed | 0.07 | 0.96 |
| Older 192 with their dates removed | 0.05 | 0.77 |

- Groups without a clear name were all called "faces" and then joined, because groups with the same name are. Now they stay apart, without a name. Under 72 photos, the number of groups is the one that separates the photos best (silhouette score), as 24 photos can be 2 places or 10.
- The usual photo of a person was only used if they were seen in 3 moments. Photos sent in a chat lose their date, so everything is one moment, and Look sorted by who was in the photo. Now it takes 3 moments, or all of them if there are fewer.

Small sets that are mostly faces are still weak: random 24-photo samples of the two demo dumps score about 0.3 (0.2 before), because a few photos of someone don't show what is usual for them.

## Layout

```
worker/     Python: pipeline + FastAPI (dump_worker/)
web/        Next.js + three.js map (one instanced mesh, GPU-tweened), and the sorting rewritten for the browser (src/sorter/)
notebooks/  Colab notebook that generates the AI demo dump
demo/       films the 30-second demo loop, frame by frame
```

## The hosted demo

GitHub Pages only serves files, so the dump you see first is sorted ahead of time. `python -m dump_worker export` saves the layout, the photos, one mosaic and about 50 searches, and `npm run build:demo` builds the same site to read those files instead of asking the worker. Names you give people last until you leave the page.

`demo/publish_pages.sh` builds it and pushes it to the `gh-pages` branch, which is also where its photos and models are kept.

## Sorting in the browser

"Sort your own photos" on the demo does the whole job on the visitor's device. `web/src/sorter/` is the worker's sorting rewritten in TypeScript. A few Web Workers read the photos (two on a phone, up to four elsewhere), another sorts them, and the map re-sorts at 16, 48, 120 and 280 photos so there's something to see early. It takes up to 500 photos.

The first visit downloads about 23 MB, plus 16 MB more at the first search:

| What | Model | Size |
|---|---|---|
| Content | TinyCLIP ViT-8M/16 (MIT), 8-bit | 9.3 MB |
| Search words | its text half | 15.3 MB |
| Finding faces | YuNet (MIT), the same as the worker | 0.2 MB |
| Telling faces apart | SFace (Apache 2.0), 8-bit | 9.9 MB |
| Running them | ONNX Runtime Web (MIT) | 3.8 MB |

`worker/scripts/export_web_models.py` makes the models. HEIC photos open directly in Safari. In other browsers a decoder (libheif, LGPL 3) is fetched the first time one shows up.

How it compares with the worker:

| | Worker | Browser |
|---|---|---|
| People, 170 demo photos | 5 | the same 5, every photo placed the same |
| People, older dump of 192 | 5 | 6: one friend split in two, nobody mixed up |
| Time, both dumps | | the same moments |
| Look, 170 demo photos | 0.96 | 0.86 |
| Look, older dump of 192 | 0.77 | 0.82 |
| Look, 3 trips of real photos (SUN397, 89 to 97 each) | | 0.81 to 0.84 |
| Top 10 search results that were right, 442 real photos | 96% | 94% |

500 real photos took 72 seconds in Chrome on a 4-core cloud machine with no GPU. It hasn't been timed on a phone.

A search shows photos within 0.06 of the best match, and nothing if the best is under 0.38. On made-up trips of real photos, that said "nothing like that" for 81% of the places that weren't there, and never for one that was. `web/tests/` checks the TypeScript against answers saved from the Python version (`worker/scripts/golden_for_web.py`).

## Demo data

The demo dump is AI-generated (no real people): `notebooks/generate_demo_dump.ipynb` makes ~230 photos of a fake weekend trip with 5 made-up friends on a Colab GPU, using RealVisXL Lightning + IP-Adapter FaceID to keep each face the same across shots. IP-Adapter FaceID and InsightFace weights are for non-commercial research use.

Without a GPU, `worker/scripts/cpu_demo_set.py` makes a rougher set with SD-Turbo on a CPU. The demo video uses that one, with the odd malformed photo taken out by hand.
