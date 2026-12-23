"""Aggregate JSON experiment results and log them to MLflow.

Tracks parameters and mean metrics for each configured assistant run.
"""

import json
from pathlib import Path

import mlflow
import numpy as np

from src import config
from src.assistant import RUNS


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("qualisight")
    for name in RUNS:
        path = Path(f"results/{name}.json")
        results = json.loads(path.read_text())
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"epochs": config.EPOCHS, "batch_size": config.BATCH_SIZE,
                               "lr": config.LEARNING_RATE, "seeds": str(config.SEEDS)})
            mlflow.log_metrics({
                key: float(np.mean([r[key] for r in results]))
                for key in results[0] if key != "seed"})
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()