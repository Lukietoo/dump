# dump.

A shared photo dump that sorts itself. Everyone on a trip opens one link and uploads their camera roll. Every photo lands on one live map, and the map re-sorts the same photos by:

- **Similar**: CLIP embeddings → UMAP. Near-duplicate bursts collapse into one group with the sharpest shot on top.
- **People**: face detection (YuNet) + face embeddings (SFace) → HDBSCAN. One island per person.
- **Time**: EXIF capture time, split into moments wherever there's a gap of 45+ minutes.
- **Color**: dominant colors via k-means in LAB, placed on a color wheel.
- **Who shot it**: one island per uploader, tinted.
- **Mosaic**: one photo rebuilt out of all the others, with tiles flying in from where each photo sat.

Text search ("beach at night") runs CLIP text embeddings against the dump.

## Layout

```
worker/     Python: pipeline + FastAPI (dump_worker/)
web/        Next.js + three.js map (one instanced mesh, GPU-tweened)
notebooks/  Colab notebook that generates the AI demo dump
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
