import csv
import random
from pathlib import Path

from src import config

DATA_DIR = Path("data") / config.CATEGORY
OUTPUT = Path("splits.csv")


def split(items, ratios, seed):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    train_end = round(len(items) * ratios[0])
    val_end = train_end + round(len(items) * ratios[1])
    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }


def main():
    groups = {}
    for image in DATA_DIR.glob("*/*/*.png"):
        folder, kind = image.parts[-3:-1]
        if folder in ("train", "test"):  # skip masks
            path = image.relative_to(DATA_DIR).as_posix()
            groups.setdefault(kind, []).append(path)
    if not groups:
        raise SystemExit(f"No images found in {DATA_DIR}")

    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "type", "split"])
        for kind, paths in sorted(groups.items()):
            ratios = config.GOOD_RATIOS if kind == "good" else config.DEFECT_RATIOS
            for name, part in split(paths, ratios, config.SEED).items():
                writer.writerows([path, kind, name] for path in part)
                print(f"{kind:8} {name:5} {len(part)}")


if __name__ == "__main__":
    main()