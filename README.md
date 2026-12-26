# dump.

Everyone on a trip opens one link and adds their photos. Dump sorts them by place, person, time, color, or who took them. You can also search ("sunset over the ocean"), pick ten for a carousel, or rebuild one photo out of all the others.

**[Try the demo](https://lukietoo.github.io/dump/)**: 170 AI-generated photos from a made-up trip, already sorted. You can also sort your own there. That runs in your browser with smaller models, so your photos never leave your device, but it's only for you: sharing one dump with friends needs the version below.

## Run it

The Python worker does the sorting:

```bash
cd worker
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m dump_worker models --dir models          # face models, about 39 MB
DUMP_MODELS=models uvicorn dump_worker.api:app --port 8000
```

The site is in `web/`:

```bash
cd web && npm install && npm run dev               # http://localhost:3000
```

To sort a folder without the site (each subfolder counts as one person's uploads):

```bash
python -m dump_worker run photos/ -o out/ --models models
```

Tests: `cd worker && pytest -q`, and `cd web && npm test`.

## What doesn't work well

- Faces it can't place go into a "not sure who" pile instead of a guess.
- It has been measured on AI-generated friends and on real photos of places, but not on a real trip with real friends.

The people in the demo are AI-generated. How the sorting and the demo photos work: [docs/notes.md](docs/notes.md).
