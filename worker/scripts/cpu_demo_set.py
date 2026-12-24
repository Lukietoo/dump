"""CPU fallback for the demo dump: SD-Turbo, 1 step, 4 to 12 s per photo on 4 cores.

Faces aren't identity-locked like the Colab notebook (IP-Adapter FaceID), so each fake friend gets a
very distinctive description instead; expect the People view to be rougher than with the notebook.

Photos are 512 x 512, the size SD-Turbo was trained at: anything taller makes it stack a second mouth
or nose under the first. Prompts also keep hands and props out of frame, its other weak spot. Look
through the result anyway and delete the odd bad one before using it.

  python scripts/cpu_demo_set.py OUT_DIR [--n 184]      (stops and resumes: photos already there are kept)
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
    "leo": "a young Black man with short hair, a light beard and a green bomber jacket",
    "hana": "a young Japanese woman with a short black bob with bangs and round glasses",
    "diego": "a young Latino man with curly brown hair, a mustache and a denim jacket",
    "nora": "a young woman with freckles and long straight ginger red hair, in a white sweater",
}
SCENES = [  # name, hours after start, duration, where people are, scenery prompts
    ("roadtrip", 0.0, 1.5, "beside a car on a coastal highway at golden hour",
     ["an empty coastal highway at golden hour", "a vintage car parked by the ocean at golden hour", "a coastal road winding along cliffs, aerial view"]),
    ("cabin", 3.0, 2.0, "in a cozy wooden cabin with warm string lights at night",
     ["a wooden cabin porch with warm string lights at night", "a campfire in front of a wooden cabin at night", "string lights hanging over a wooden deck at night"]),
    ("breakfast", 15.5, 1.0, "in a sunny diner",
     ["overhead shot of pancakes with berries on a diner table", "a stack of pancakes with syrup, close-up", "iced coffee and fried eggs on a diner table"]),
    ("beach", 18.0, 3.0, "on a bright beach with turquoise water",
     ["turquoise waves on a white sand beach, aerial view", "a striped umbrella on a white sand beach", "palm trees over turquoise water"]),
    ("sunset", 23.0, 1.0, "on a cliff at a pink and orange sunset",
     ["a pink and orange sunset over the ocean from a cliff", "palm tree silhouettes against a pink sunset", "sun setting into the ocean, orange sky"]),
    ("dinner", 25.0, 1.5, "in a taco restaurant with pink neon light",
     ["street tacos on a plate under pink neon light", "a margarita with lime under pink neon light", "a taco restaurant with pink neon signs at night"]),
    ("party", 28.0, 2.5, "at a house party with purple and blue LED lights",
     ["a disco ball with purple and blue light beams", "purple and blue stage lights over a dance floor, haze", "balloons and confetti under purple and blue lights"]),
    ("hike", 39.0, 3.0, "on a redwood forest trail",
     ["a foggy redwood forest trail in the morning", "looking up at tall redwood trees, morning fog", "ferns beside a wooden bridge in a redwood forest"]),
]
ACTIONS = ["laughing", "smiling at the camera", "smiling", "with a big grin", "looking at the camera"]
STYLE = "candid iphone photo, natural light, realistic"
UPLOADERS = ["alex", "sam", "jordan"]
START = datetime(2026, 7, 17, 17, 30)
PEOPLE_SHARE = 0.6
SIZE = 512


def plan(n: int) -> list[dict]:
    """Every photo to make: the friends take turns, so each one shows up equally often."""
    rng = random.Random(7)
    shots, turn = [], 0
    for _, start_h, dur_h, setting, scenery in SCENES:
        per_scene = n // len(SCENES)
        for j in range(per_scene):
            if j < round(per_scene * PEOPLE_SHARE):
                friend = list(FRIENDS.values())[turn % len(FRIENDS)]
                turn += 1
                prompt = f"portrait photo of {friend}, {rng.choice(ACTIONS)}, {setting}"
            else:
                prompt = scenery[j % len(scenery)]
            shots.append({
                "prompt": f"{prompt}, {STYLE}", "seed": rng.randrange(10**6), "uploader": rng.choice(UPLOADERS),
                "taken": START + timedelta(hours=start_h + rng.random() * dur_h),
            })
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=184)
    args = ap.parse_args()
    # recent Intel server cores do bfloat16 in hardware, about 3x faster
    cpuinfo = Path("/proc/cpuinfo")
    fast = cpuinfo.exists() and "amx_bf16" in cpuinfo.read_text()
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.bfloat16 if fast else torch.float32)
    pipe.set_progress_bar_config(disable=True)
    for k, shot in enumerate(plan(args.n), 1):
        file = Path(args.out) / shot["uploader"] / f"IMG_{k:04d}.jpg"
        if file.exists():
            continue
        img = pipe(prompt=shot["prompt"], num_inference_steps=1, guidance_scale=0.0, width=SIZE, height=SIZE,
                   generator=torch.Generator().manual_seed(shot["seed"])).images[0]
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = shot["taken"].strftime("%Y:%m:%d %H:%M:%S")
        file.parent.mkdir(parents=True, exist_ok=True)
        img.save(file, quality=92, exif=exif)
        print(k, shot["prompt"][:70], flush=True)


if __name__ == "__main__":
    main()
