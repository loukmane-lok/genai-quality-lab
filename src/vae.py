"""Train a VAE and generate synthetic defect images."""

import csv
import itertools
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.utils import save_image

from src import config
from src.generate import PROMPTS

DATA_DIR = Path("data") / config.CATEGORY
OUT_DIR = Path("data/synthetic/vae/defect")
LATENT, SIZE, STEPS, SAMPLES = 64, 128, 2000, 110


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [3, 32, 64, 128, 256]
        encoder, decoder = [], []
        for i, o in itertools.pairwise(channels):
            encoder += [nn.Conv2d(i, o, 4, 2, 1), nn.ReLU()]
        for i, o in zip(channels[::-1], channels[::-1][1:]):
            decoder += [nn.ConvTranspose2d(i, o, 4, 2, 1), nn.ReLU()]
        decoder[-1] = nn.Sigmoid()  # pixels in [0, 1]
        self.encoder = nn.Sequential(*encoder, nn.Flatten())
        self.to_latent = nn.Linear(256 * 8 * 8, 2 * LATENT)
        self.from_latent = nn.Linear(LATENT, 256 * 8 * 8)
        self.decoder = nn.Sequential(*decoder)

    def decode(self, z):
        return self.decoder(self.from_latent(z).view(-1, 256, 8, 8))

    def forward(self, x):
        mu, logvar = self.to_latent(self.encoder(x)).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar


def main():
    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    with open("splits.csv") as file:
        images = [Image.open(DATA_DIR / r["path"]).convert("RGB").resize((SIZE, SIZE))
                  for r in csv.DictReader(file)
                  if r["split"] == "train" and r["type"] in PROMPTS]
    augment = transforms.Compose([transforms.RandomRotation(180), transforms.ToTensor()])

    model = VAE().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    start = time.time()
    for step in range(STEPS):
        batch = torch.stack([augment(i) for i in random.choices(images, k=16)]).cuda()
        output, mu, logvar = model(batch)
        reconstruction = (output - batch).pow(2).sum(dim=(1, 2, 3)).mean()
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
        optimizer.zero_grad()
        (reconstruction + kl).backward()
        optimizer.step()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        samples = model.decode(torch.randn(SAMPLES, LATENT).cuda())
    for index, sample in enumerate(samples):
        save_image(sample, OUT_DIR / f"{index}.png")
    Path("results").mkdir(exist_ok=True)
    save_image(samples[:8], "results/vae_samples.png")
    print(f"Time: {time.time() - start:.0f}s, "
          f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()