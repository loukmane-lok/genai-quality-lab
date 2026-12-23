# QualiSight

**AI visual inspection with human-approved reports.**

![CI](https://github.com/loukmane-lok/genai-quality-lab/actions/workflows/ci.yml/badge.svg)

## Summary

- **Situation:** manufacturers have many images of good parts but few examples of defects.
- **Task:** build an inspection prototype and answer one question: _does synthetic data improve defect detection on unseen real images?_
- **Action:** trained a ResNet18 detector, compared real-only training with VAE and diffusion augmentation, and built a web app where an LLM drafts a report that a person approves.
- **Result:** the real-only detector reached **100% precision and 90.4% recall** (mean of 3 seeds, 106 test images). **Neither generator clearly improved detection.**

**Business value:** flags suspect parts for manual checking, keeps a human in control of reports, runs locally with no paid API, and shows that synthetic data should be measured before it is adopted.

## Problem and data

Binary classification (good vs. defect) on the `metal_nut` category of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). Defect types: bent, color, flip, scratch.

| Split      | Good | Defect | bent / color / flip / scratch |
| ---------- | ---- | ------ | ----------------------------- |
| Train      | 145  | 29     | 8 / 7 / 7 / 7                 |
| Validation | 36   | 19     | 5 / 4 / 5 / 5                 |
| Test       | 61   | 45     | 12 / 11 / 11 / 11             |

The split is stratified by type, seeded (42), saved in `splits.csv` and made **before any generation**. It differs from the official MVTec split, so **scores are not comparable to published benchmarks**.

## Models and decisions

| Decision                                           | Why                                                 |
| -------------------------------------------------- | --------------------------------------------------- |
| ResNet18 pretrained on ImageNet                    | Too few images to train from scratch; light to run  |
| Weighted loss                                      | Good images outnumber defects 5 to 1 in training    |
| Rotations, no mirroring                            | A mirrored good nut can look like the `flip` defect |
| Best checkpoint and threshold chosen on validation | Test is used only for scoring                       |
| Stable Diffusion 1.5, inpainting pipeline          | Pretrained, changes only the defect area            |
| Small VAE                                          | Required second family; cheap to train              |
| No `flip` generation                               | Whole-part error; baseline already detected it      |
| Deploy the baseline                                | Neither generator improved F1                       |
| Local LLM through Ollama                           | No paid API; model set in `config.py`               |
| LangGraph                                          | Makes the check, retry and human pause explicit     |

## Method

- **Detector:** 256 px, AdamW, learning rate 1e-4, batch 32, 15 epochs, seeds 0, 1, 2. Best checkpoint by validation loss; threshold maximizing validation F1.
- **Diffusion:** `stable-diffusion-v1-5/stable-diffusion-v1-5`, 512 px, dilated mask, mask crop, strength 0.25, 30 steps. 5 variants of 22 training defects = 110 images.
- **VAE:** 128 px, latent size 64, 2000 steps, batch 16, Adam 1e-3. Trained on the same 22 defects; 110 samples.
- **Metrics:** precision (false alarms), recall (missed defects), F1, AUROC (threshold-independent), recall per defect type.

## Results

Mean ± standard deviation over 3 seeds, same real test set.

| Metric          | Real only         | + VAE             | + Diffusion       |
| --------------- | ----------------- | ----------------- | ----------------- |
| Precision       | **1.000 ± 0.000** | 0.992 ± 0.011     | 0.964 ± 0.036     |
| Recall          | **0.904 ± 0.042** | 0.889 ± 0.036     | **0.904 ± 0.038** |
| F1              | **0.949 ± 0.024** | 0.937 ± 0.021     | 0.931 ± 0.003     |
| AUROC           | 0.995 ± 0.004     | **0.997 ± 0.002** | 0.991 ± 0.005     |
| Recall, bent    | 0.917             | **0.944**         | 0.889             |
| Recall, color   | **0.939**         | 0.879             | 0.909             |
| Recall, flip    | 1.000             | 1.000             | 1.000             |
| Recall, scratch | 0.758             | 0.727             | **0.818**         |

**Conclusion:** no measurable benefit. Differences are small relative to the test size. The diffusion gain on scratches is less than one image on average.

**Likely reasons (hypotheses, not tested):** the baseline was already strong; diffusion images are near-copies of real defects; VAE samples are expected to be blurry.

## Limitations and risks

- One product category and a small test set.
- Very few real defects, so limited variety for the generators.
- The app uses the seed 0 model, while reliability figures are 3-seed means.
- The score is not a calibrated probability.
- Images other than metal nuts still get a verdict, which is meaningless.
- The number check cannot detect false comparisons or misattributed numbers. Human review is required.
- Leakage: generators use training images only. Near-duplicate photos across splits were not checked.
- Reports are kept in memory and lost on restart. No authentication.
- Dependency versions are not pinned.

## Recommendations

- Collect more real defects, especially scratches, and a larger test set.
- Test the few-shot case (for example 2 defects per type), where augmentation has more room to help.
- Compare with an anomaly detector such as PatchCore.
- Try generators designed for few-shot defects, such as AnomalyDiffusion.
- Add defect localization before using the app on a production line.

## Architecture

```mermaid
flowchart LR
    U[Operator] --> W[Web UI] --> A[FastAPI]
    A --> D[ResNet18: verdict and action]
    D --> L[LLM draft]
    L --> C{Numbers verified?}
    C -- "no, up to 3 drafts" --> L
    C --> H{Human review}
    H -- change request --> L
    H -- approved --> P[PDF report]
```

The detector decides, code sets the action, the LLM only writes, and a person approves.

## File tree

```text
├── .github/workflows/ci.yml   # lint, test, Docker build, publish
├── src/
│   ├── config.py              # settings
│   ├── split.py               # train/val/test split
│   ├── train.py               # detector training and evaluation
│   ├── generate.py            # diffusion study
│   ├── synthesize.py          # diffusion dataset
│   ├── vae.py                 # VAE and samples
│   ├── inference.py           # single-image verdict
│   ├── assistant.py           # LangGraph assistant
│   ├── api.py                 # FastAPI
│   ├── pdf.py                 # PDF export
│   ├── log_mlflow.py          # experiment tracking
│   └── index.html             # web UI
├── tests/
├── results/                   # metrics and samples
├── splits.csv
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```

`data/` and `models/` are not versioned.

## Run the app

Needs Python 3.10, [Ollama](https://ollama.com/download), `models/baseline_0.pt` (from training) and `results/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:0.6b
uvicorn src.api:app
```

Open `http://127.0.0.1:8000`. To use another model: `LLM_MODEL=<name> uvicorn src.api:app`.

**Docker (Linux, Ollama on the host):**

```bash
docker build -t qualisight .
docker run --network host -v "$PWD/models:/app/models" -v "$PWD/results:/app/results" qualisight
```

### Choose the report model

Any [Ollama](https://ollama.com/library) chat model can write the report; the default is `qwen3:0.6b`. Larger models need more RAM and are slower.

```bash
ollama pull <model>
LLM_MODEL=<model> uvicorn src.api:app
```

With Docker, add `-e LLM_MODEL=<model>` to `docker run`. To change the default, edit `LLM_MODEL` in `src/config.py`. The PDF footer names the configured model.

## Reproduce the experiments

Download `metal_nut` into `data/metal_nut/`. Use a GPU (Colab T4); Colab already includes `diffusers`, `transformers` and `accelerate`.

```bash
python -m src.split
python -m src.train              # real only
python -m src.generate           # diffusion study
python -m src.synthesize         # diffusion images
python -m src.train diffusion
python -m src.vae                # VAE images
python -m src.train vae
```

**Tracking and tests:**

```bash
pip install -r requirements-dev.txt mlflow
ruff check . && pytest
python -m src.log_mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Licences, resources and AI use

| Resource                             | Licence                          |
| ------------------------------------ | -------------------------------- |
| MVTec AD, and images derived from it | CC BY-NC-SA 4.0 (non-commercial) |
| Stable Diffusion 1.5                 | CreativeML OpenRAIL-M            |
| Qwen3                                | Apache 2.0                       |

A commercial deployment needs its own data: MVTec AD cannot be used commercially.

## References

- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Rombach et al., [Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
- [PatchCore](https://arxiv.org/abs/2106.08265)
- [AnomalyDiffusion](https://arxiv.org/abs/2312.05767)
