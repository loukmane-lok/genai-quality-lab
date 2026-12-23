"""Generate synthetic metal nut defects using Stable Diffusion inpainting."""
import csv
import time
from pathlib import Path

import torch
from diffusers import AutoPipelineForInpainting
from diffusers.utils import make_image_grid
from PIL import Image, ImageFilter

from src import config

DATA_DIR = Path("data") / config.CATEGORY
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
PROMPTS = {
    "bent": "bent deformed edge of a metal nut",
    "color": "paint stain on a metal nut",
    "scratch": "scratch on a metal nut",
}


def load_pair(row):
    image = Image.open(DATA_DIR / row["path"]).convert("RGB").resize((512, 512))
    name = f"{Path(row['path']).stem}_mask.png"
    mask = Image.open(DATA_DIR / "ground_truth" / row["type"] / name).convert("L")
    mask = mask.resize((512, 512), Image.NEAREST).filter(ImageFilter.MaxFilter(15))
    return image, mask


def generate(pipe, image, mask, kind, strength=0.25, steps=30, seed=0):
    output = pipe(
        prompt=PROMPTS[kind], image=image, mask_image=mask,
        strength=strength, num_inference_steps=steps,
        padding_mask_crop=32,  # crop around the defect, upscale, paste back
        generator=torch.Generator("cuda").manual_seed(seed),
    ).images[0]
    return Image.composite(output, image, mask)  # keep the rest untouched


def main():
    with open("splits.csv") as file:
        row = next(r for r in csv.DictReader(file)
                   if r["split"] == "train" and r["type"] == "scratch")
    image, mask = load_pair(row)
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16").to("cuda")

    out_dir = Path("results/study")
    out_dir.mkdir(parents=True, exist_ok=True)
    studies = {"strength": [0.15, 0.25, 0.35, 0.5], "steps": [20, 30, 50], "seed": [0, 1, 2]}
    for name, values in studies.items():
        start = time.time()
        images = [generate(pipe, image, mask, "scratch", **{name: v}) for v in values]
        print(f"{name} {values}: {time.time() - start:.1f}s")
        make_image_grid([image, *images], 1, len(images) + 1).save(out_dir / f"{name}.png")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()