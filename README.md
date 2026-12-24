# dump.

A shared photo dump that sorts itself. Everyone on a trip opens one link and uploads their camera roll. Every photo lands on one live map, and the map re-sorts the same photos by:

- **Look**: CLIP scores every photo against ~60 scene tags, k-means groups them, and each group is an island named for what it has most of ("beach", "string lights"). Each photo is compared with the usual photo of the same person, so a group is a place, not a face. UMAP decides which islands sit near each other. A group with no clear match gets a plainer name instead of a guess.
- **People**: face detection (YuNet) + face embeddings (SFace), clustered into one island per person. Click a name to change it: it follows the face through later uploads. Faces that match nobody go to "not sure who".
- **Time**: EXIF capture time, split into moments wherever there's a gap of 45+ minutes.
- **Color**: dominant colors via k-means in LAB, sorted into one gradient.
- **Who shot it**: one island per uploader, tinted.

The same photos also show as a **gallery**, a **carousel** (the best 10 shots, no near-duplicates, swap any slide, save as 1080 x 1350 JPEGs) and a **mosaic** (one photo rebuilt out of all the others).

Text search ("sunset over the ocean") runs CLIP text embeddings against the dump, and says so when nothing matches. iPhone HEIC photos work, and a file that can't be read is skipped instead of holding up everyone else.

## Layout

```
worker/     Python: pipeline + FastAPI (dump_worker/)
web/        Next.js + three.js map (one instanced mesh, GPU-tweened)
notebooks/  Colab notebook that generates the AI demo dump
demo/       films the 30-second demo loop, frame by frame
```

## Run it

```bash
# worker
cd worker
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m dump_worker models --dir models          # face models, ~39 MB
DUMP_MODELS=models uvicorn dump_worker.api:app --port 8000

# web
cd web && npm install && npm run dev               # http://localhost:3000
```

Or batch a folder without the API (subfolders become uploaders):

```bash
python -m dump_worker run photos/ -o out/ --models models
python -m dump_worker mosaic out/ <photo_id>
```

Tests: `cd worker && pytest -q`.

## Demo data

The demo dump is AI-generated (no real people): `notebooks/generate_demo_dump.ipynb` makes ~230 photos of a fake weekend trip with 5 made-up friends on a Colab GPU, using RealVisXL Lightning + IP-Adapter FaceID to keep each face the same across shots. IP-Adapter FaceID and InsightFace weights are for non-commercial research use.

Without a GPU, `worker/scripts/cpu_demo_set.py` makes a rougher set with SD-Turbo on a CPU. The demo video uses that one, with the odd malformed photo taken out by hand.
