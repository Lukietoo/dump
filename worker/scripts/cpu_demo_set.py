"""CPU fallback for the demo dump: SD-Turbo, 1 step, ~10 s per photo on 4 cores.

Faces aren't identity-locked like the Colab notebook (IP-Adapter FaceID), so each fake friend gets a
very distinctive description instead; expect the People view to be rougher than with the notebook.

  python scripts/cpu_demo_set.py OUT_DIR [--n 160]
"""
import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image
from PIL import Image

FRIENDS = {
    "maya": "a young South Asian woman with long wavy black hair, gold hoop earrings and a yellow sundress",
    "leo": "a young Black man with short twists, a light beard and a green bomber jacket",
    "hana": "a young Japanese woman with a short black bob with bangs and round glasses",
    "diego": "a young Latino man with curly brown hair, a thick mustache and a denim jacket",
    "nora": "a young white woman with freckles and a long red braid",
}
SCENES = [  # name, hours after start, duration, setting, scenery prompt
    ("roadtrip", 0.0, 1.5, "in a car on a coastal highway at golden hour", "a coastal highway through a car windshield at golden hour"),
    ("cabin", 3.0, 2.0, "in a cozy wooden cabin with warm string lights at night", "a wooden cabin porch with warm string lights at night"),
    ("breakfast", 15.5, 1.0, "at a sunny diner booth", "overhead shot of pancakes, eggs and iced coffee on a diner table"),
    ("beach", 18.0, 3.0, "on a bright beach with turquoise water", "turquoise waves on a white sand beach with a striped umbrella"),
    ("sunset", 23.0, 1.0, "on a cliff at a pink and orange sunset", "a pink and orange sunset over the ocean from a cliff"),
    ("dinner", 25.0, 1.5, "at a taco restaurant under pink neon light", "street tacos and a margarita under pink neon light"),
    ("party", 28.0, 2.5, "at a house party with purple and blue LED lights", "purple and blue LED lights over a crowded dance floor"),
    ("hike", 39.0, 3.0, "on a foggy redwood forest trail", "a foggy redwood forest trail in the morning"),
]
ACTIONS = ["laughing", "smiling at the camera", "looking away", "holding a drink", "sitting down", "candid side profile"]
STYLE = "candid iphone photo, natural light, realistic"
UPLOADERS = ["alex", "sam", "jordan"]
START = datetime(2026, 7, 17, 17, 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=160)
    args = ap.parse_args()
    torch.set_num_threads(4)
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    rng = random.Random(7)
    per_scene = args.n // len(SCENES)
    k = 0
    for name, start_h, dur_h, setting, scenery in SCENES:
        for j in range(per_scene):
            who = rng.choice(list(FRIENDS)) if rng.random() < 0.65 else None
            prompt = f"photo of {FRIENDS[who]} {rng.choice(ACTIONS)}, {setting}" if who else scenery
            when = START + timedelta(hours=start_h + rng.random() * dur_h)
            burst = 2 if rng.random() < 0.15 else 1
            seed = rng.randrange(10**6)
            up = rng.choice(UPLOADERS)
            for b in range(burst):
                g = torch.Generator().manual_seed(seed + b)  # neighboring seed = near-duplicate-ish shot
                img = pipe(prompt=f"{prompt}, {STYLE}", num_inference_steps=1, guidance_scale=0.0,
                           width=512, height=640, generator=g).images[0]
                exif = Image.Exif()
                exif.get_ifd(0x8769)[36867] = (when + timedelta(seconds=3 * b)).strftime("%Y:%m:%d %H:%M:%S")
                d = Path(args.out) / up
                d.mkdir(parents=True, exist_ok=True)
                k += 1
                img.save(d / f"IMG_{k:04d}.jpg", quality=90, exif=exif)
            print(name, k, flush=True)


if __name__ == "__main__":
    main()
