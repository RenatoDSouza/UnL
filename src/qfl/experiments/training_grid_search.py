"""Training Grid Search engine to optimize federated learning hyperparameters."""

from __future__ import annotations

import csv
import json
import logging
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from qfl.experiments.pipeline import (
    _build_clients,
    _build_model_from_weights,
    _split_clients,
    load_unlearning_config,
)
from qfl.federated.metrics import evaluate_accuracy
from qfl.federated.strategy import FederatedTrainingRun
from qfl.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def run_training_grid_search(
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    grid_dir = output_dir / "outputs" / "grid_search"
    grid_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        import yaml
        raw_config = yaml.safe_load(f)

    train_grid_cfg = raw_config.get("training_grid_search", {})
    lrs = train_grid_cfg.get("train_lr", [0.05, 0.10, 0.15, 0.20])
    epochs_list = train_grid_cfg.get("train_epochs", [10, 15, 20])
    layers_list = train_grid_cfg.get("num_layers", [2, 3])
    reuploads_list = train_grid_cfg.get("data_reuploads", [2, 3])

    seeds = raw_config.get("seeds", [42, 43])[:2]
    encodings = raw_config.get("encodings", ["angle", "reupload"])
    num_rounds = raw_config.get("num_rounds", 20)
    feature_mode = raw_config.get("feature_mode", "backdoor")
    n_features = raw_config.get("n_features", 8)
    max_samples = raw_config.get("max_samples_per_client", 120)

    results: list[dict[str, Any]] = []

    for seed in seeds:
        for encoding in encodings:
            for lr in lrs:
                for epochs in epochs_list:
                    for num_layers in layers_list:
                        for data_reuploads in reuploads_list:
                            run_id = f"train_{encoding}_seed-{seed}_lr-{lr}_ep-{epochs}_l-{num_layers}_r-{data_reuploads}"
                            run_file = grid_dir / f"{run_id}.json"

                            if run_file.exists():
                                try:
                                    with open(run_file, "r", encoding="utf-8") as rf:
                                        saved = json.load(rf)
                                    if saved.get("status") == "completed":
                                        LOGGER.info("Skipping completed training grid run: %s", run_id)
                                        results.append(saved)
                                        continue
                                except Exception:
                                    pass

                            LOGGER.info("Running training grid combination: %s", run_id)
                            run_record = {
                                "run_id": run_id,
                                "encoding": encoding,
                                "seed": seed,
                                "train_lr": lr,
                                "train_epochs": epochs,
                                "num_layers": num_layers,
                                "data_reuploads": data_reuploads,
                                "status": "running",
                            }
                            with open(run_file, "w", encoding="utf-8") as wf:
                                json.dump(run_record, wf, indent=2)

                            t0 = time.perf_counter()
                            try:
                                _, clients, server = _build_clients(
                                    num_clients=raw_config.get("num_clients", 5),
                                    dataset_path=raw_config.get("dataset_path"),
                                    prefer_gpu=raw_config.get("prefer_gpu", True),
                                    encoding=encoding,
                                    data_reuploads=data_reuploads,
                                    max_samples_per_client=max_samples,
                                    feature_mode=feature_mode,
                                    n_features=n_features,
                                    train_epochs=epochs,
                                    train_lr=lr,
                                    num_layers=num_layers,
                                    seed=seed,
                                )
                                training_run = FederatedTrainingRun(server=server, clients=clients)
                                partial_results = training_run.run(num_rounds=num_rounds)
                                duration = time.perf_counter() - t0

                                final_weights = np.asarray(partial_results[-1].global_weights, dtype=float)
                                model = _build_model_from_weights(
                                    clients[0].x_train.shape[1],
                                    final_weights,
                                    raw_config.get("prefer_gpu", True),
                                    encoding,
                                    data_reuploads,
                                    num_layers,
                                )
                                split = _split_clients(clients, raw_config.get("excluded_client_id", "client_0"))

                                forget_acc = evaluate_accuracy(model, split.forget_x, split.forget_y)
                                retain_acc = evaluate_accuracy(model, split.retain_x, split.retain_y)

                                run_record.update({
                                    "status": "completed",
                                    "duration": duration,
                                    "forget_accuracy": forget_acc,
                                    "retain_accuracy": retain_acc,
                                })
                                results.append(run_record)
                            except Exception as e:
                                run_record.update({
                                    "status": "failed",
                                    "error_type": type(e).__name__,
                                    "error_message": str(e),
                                    "traceback": traceback.format_exc(),
                                })
                                results.append(run_record)

                            with open(run_file, "w", encoding="utf-8") as wf:
                                json.dump(run_record, wf, indent=2)

    # Select best training hyperparameters (maximizing retain accuracy)
    completed = [r for r in results if r.get("status") == "completed"]
    if not completed:
        best_training = {"train_lr": 0.20, "train_epochs": 20, "num_layers": 2, "data_reuploads": 2}
    else:
        combo_scores: dict[tuple[float, int, int, int], list[float]] = {}
        for r in completed:
            key = (r["train_lr"], r["train_epochs"], r["num_layers"], r["data_reuploads"])
            combo_scores.setdefault(key, []).append(r["retain_accuracy"])

        best_k = max(combo_scores.keys(), key=lambda k: float(np.mean(combo_scores[k])))
        best_training = {
            "train_lr": best_k[0],
            "train_epochs": best_k[1],
            "num_layers": best_k[2],
            "data_reuploads": best_k[3],
            "mean_retain_accuracy": float(np.mean(combo_scores[best_k])),
        }

    best_file = grid_dir / "best_training_hyperparameters.json"
    with open(best_file, "w", encoding="utf-8") as bf:
        json.dump(best_training, bf, indent=2)

    # CSV Summary
    csv_path = grid_dir / "training_grid_results.csv"
    if completed:
        keys = ["run_id", "encoding", "seed", "train_lr", "train_epochs", "num_layers", "data_reuploads", "retain_accuracy", "forget_accuracy", "duration"]
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=keys)
            writer.writeheader()
            for r in completed:
                writer.writerow({k: r.get(k) for k in keys})

    return {"best_training_hyperparameters": best_training, "total_runs": len(results), "completed_runs": len(completed)}
