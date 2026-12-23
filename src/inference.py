"""Inference utilities for binary defect classification with a ResNet-18 model.

Loads the cached model and calibrated threshold, then evaluates PIL images into
GOOD or DEFECT verdicts with a sigmoid confidence score and threshold reporting.
"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from src.train import EVAL_TRANSFORM


@lru_cache
def load_model():
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load("models/baseline_0.pt", map_location="cpu"))
    results = json.loads(Path("results/baseline.json").read_text())
    return model.eval(), results[0]["threshold"]


@torch.no_grad()
def inspect(image):
    model, threshold = load_model()
    score = model(EVAL_TRANSFORM(image).unsqueeze(0)).sigmoid().item()
    defect = score >= threshold
    return {"verdict": "DEFECT" if defect else "GOOD",
            "score": f"{score:.3f}", "threshold": f"{threshold:.3f}",
            "action": "Set aside for manual check" if defect
            else "Accept, subject to routine spot checks"}