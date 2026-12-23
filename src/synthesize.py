"""Generate synthetic metal nut defect images for training data augmentation."""

import csv
from pathlib import Path

import torch
from diffusers import AutoPipelineForInpainting

from src.generate import MODEL, PROMPTS, generate, load_pair

OUT_DIR = Path("data/synthetic/diffusion")
VARIANTS = 5


def main():
    with open("splits.csv") as file:
        rows = [r for r in csv.DictReader(file)
                if r["split"] == "train" and r["type"] in PROMPTS]
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16").to("cuda")

    for row in rows:
        image, mask = load_pair(row)
        out_dir = OUT_DIR / row["type"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for seed in range(VARIANTS):
            result = generate(pipe, image, mask, row["type"],
                              strength=0.25, steps=30, seed=seed)
            result.save(out_dir / f"{Path(row['path']).stem}_{seed}.png")
    print(f"Saved {len(rows) * VARIANTS} images")


if __name__ == "__main__":
    main()