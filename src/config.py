import os

SEED = 42
CATEGORY = "metal_nut"
IMAGE_SIZE = 256
# (train, val); test gets the rest
GOOD_RATIOS = (0.6, 0.15)
DEFECT_RATIOS = (0.3, 0.2)
SEEDS = (0, 1, 2)
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:0.6b")