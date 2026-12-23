"""Train and evaluate a ResNet-18 binary classifier for metal nut defect detection."""
import csv
import json
import random
from pathlib import Path
import sys

SYNTH_DIR = Path("data/synthetic/diffusion")

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src import config

DATA_DIR = Path("data") / config.CATEGORY
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
TRAIN_TRANSFORM = transforms.Compose([transforms.RandomRotation(180), EVAL_TRANSFORM])


class NutDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(DATA_DIR / row["path"]).convert("RGB")
        return self.transform(image), float(row["type"] != "good")


def loader(rows, transform, shuffle=False):
    return DataLoader(NutDataset(rows, transform), config.BATCH_SIZE,
                      shuffle=shuffle, num_workers=2)


@torch.no_grad()
def predict(model, data):
    model.eval()
    logits, labels = zip(*[(model(x.to(DEVICE)).squeeze(1).cpu(), y) for x, y in data])
    return torch.cat(logits), torch.cat(labels).float()


def run(rows, seed, name):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    train = loader(parts["train"], TRAIN_TRANSFORM, shuffle=True)
    val = loader(parts["val"], EVAL_TRANSFORM)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(DEVICE)

    n_defect = sum(r["type"] != "good" for r in parts["train"])
    weight = torch.tensor((len(parts["train"]) - n_defect) / n_defect)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    best_loss, checkpoint = float("inf"), Path(f"models/{name}_{seed}.pt")
    checkpoint.parent.mkdir(exist_ok=True)
    for _ in range(config.EPOCHS):
        model.train()
        for x, y in train:
            optimizer.zero_grad()
            loss = criterion(model(x.to(DEVICE)).squeeze(1), y.float().to(DEVICE))
            loss.backward()
            optimizer.step()
        logits, labels = predict(model, val)
        val_loss = criterion(logits.to(DEVICE), labels.to(DEVICE)).item()
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint))

    # Threshold that maximizes F1 on val
    logits, labels = predict(model, val)
    precision, recall, thresholds = precision_recall_curve(labels, logits.sigmoid())
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    threshold = float(thresholds[f1[:-1].argmax()])

    logits, labels = predict(model, loader(parts["test"], EVAL_TRANSFORM))
    scores = logits.sigmoid()
    preds = scores >= threshold
    metrics = {
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
        "auroc": roc_auc_score(labels, scores),
    }
    # Share of each defect type that was detected
    for kind in sorted({r["type"] for r in parts["test"]} - {"good"}):
        hits = [bool(p) for p, r in zip(preds, parts["test"]) if r["type"] == kind]
        metrics[f"recall_{kind}"] = sum(hits) / len(hits)
    return metrics | {"threshold": threshold, "seed": seed}

def synthetic_rows():
    paths = sorted(SYNTH_DIR.glob("*/*.png"))
    if not paths:
        raise SystemExit(f"No images found in {SYNTH_DIR}")
    # ".." goes from data/metal_nut back to data/
    return [{"path": f"../synthetic/diffusion/{p.parent.name}/{p.name}",
             "type": p.parent.name, "split": "train"} for p in paths]

def main():
    with open("splits.csv") as file:
        rows = list(csv.DictReader(file))
    
    name = "diffusion" if "--synthetic" in sys.argv else "baseline"
    if name == "diffusion":
        rows += synthetic_rows()
    results = [run(rows, seed, name) for seed in config.SEEDS]
    for key in results[0]:
        if key not in ("seed", "threshold"):
            values = [r[key] for r in results]
            print(f"{key:14} {np.mean(values):.3f} ± {np.std(values):.3f}")

    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()