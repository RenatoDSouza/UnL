#!/usr/bin/env python3
"""Run Final 10-Seed Experiment for Version 3."""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qfl.evaluation.bootstrap import bootstrap_metric_ci
from qfl.evaluation.mia import evaluate_multiple_mias
from qfl.evaluation.retrain_distance import compute_retrain_distances
from qfl.experiments.pipeline import (
    _build_clients,
    _build_model_from_weights,
    _split_clients,
    load_unlearning_config,
)
from qfl.federated.hybrid_unlearning import HybridSHAPQFIUnlearner
from qfl.federated.metrics import evaluate_accuracy
from qfl.federated.mia import membership_inference_auc
from qfl.federated.strategy import FederatedServer, FederatedTrainingRun
from qfl.federated.unlearning import QFIUnlearningRun
from qfl.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def main():
    configure_logging()
    config_path = ROOT / "experiments" / "3_version" / "configs" / "full_experiment.yaml"
    best_hyper_file = ROOT / "experiments" / "3_version" / "outputs" / "grid_search" / "best_hyperparameters.json"
    output_dir = ROOT / "experiments" / "3_version" / "outputs" / "final_runs"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        import yaml
        raw_config = yaml.safe_load(f)

    # Load optimal hyperparameters from grid search if available
    if best_hyper_file.exists():
        with open(best_hyper_file, "r", encoding="utf-8") as bf:
            best_hp = json.load(bf)
        raw_config["hyperparameters"].update(best_hp)
        LOGGER.info("Loaded optimal hyperparameters from grid search: %s", best_hp)

    mask_quantile = raw_config["hyperparameters"]["mask_quantile"]
    unlearn_lr = raw_config["hyperparameters"]["unlearn_lr"]
    damping = raw_config["hyperparameters"]["damping"]
    seeds = raw_config.get("seeds", [42, 43, 44, 45, 46, 47, 48, 49, 50, 51])
    encodings = raw_config.get("encoding_modes", ["angle", "iqp", "reupload"])
    max_steps = raw_config.get("unlearning", {}).get("max_steps", 20)

    final_results = []

    for seed in seeds:
        for encoding in encodings:
            run_id = f"{encoding}_seed-{seed}"
            run_file = output_dir / f"{run_id}.json"

            if run_file.exists():
                try:
                    with open(run_file, "r", encoding="utf-8") as rf:
                        saved = json.load(rf)
                    if saved.get("status") == "completed":
                        LOGGER.info("Skipping completed final run: %s", run_id)
                        final_results.append(saved)
                        continue
                except Exception:
                    pass

            LOGGER.info("Starting final experiment run: %s", run_id)
            base_payload = {**raw_config, "seed": seed, "seeds": [seed], "encoding_modes": [encoding]}
            exp_config = load_unlearning_config(base_payload)

            _, clients, server = _build_clients(
                num_clients=exp_config.num_clients,
                dataset_path=exp_config.dataset_path,
                prefer_gpu=exp_config.prefer_gpu,
                encoding=encoding,
                data_reuploads=exp_config.data_reuploads,
                max_samples_per_client=exp_config.max_samples_per_client,
                feature_mode=exp_config.feature_mode,
                n_features=exp_config.n_features,
                train_epochs=exp_config.train_epochs,
                train_lr=exp_config.train_lr,
                num_layers=exp_config.num_layers,
                seed=seed,
            )
            training_run = FederatedTrainingRun(server=server, clients=clients)
            unlearning_run = QFIUnlearningRun(
                training_run=training_run,
                excluded_client_id=exp_config.excluded_client_id,
                prefer_gpu=exp_config.prefer_gpu,
                encoding=encoding,
                data_reuploads=exp_config.data_reuploads,
            )
            base_res = unlearning_run.run(num_rounds=exp_config.num_rounds)
            final_weights = np.asarray(base_res["global_weights"], dtype=float)

            base_model = _build_model_from_weights(
                clients[0].x_train.shape[1],
                final_weights,
                exp_config.prefer_gpu,
                encoding,
                exp_config.data_reuploads,
                exp_config.num_layers,
            )
            split = _split_clients(clients, exp_config.excluded_client_id)

            # Retrain reference without excluded client
            retrain_server = FederatedServer(initial_weights=0.1 * np.random.randn(*base_model.weights.shape))
            retrain_run = FederatedTrainingRun(server=retrain_server, clients=split.active_clients)
            t_retrain_start = time.perf_counter()
            retrain_partial = retrain_run.run(num_rounds=exp_config.num_rounds)
            retrain_duration = time.perf_counter() - t_retrain_start

            retrain_weights = np.asarray(retrain_partial[-1].global_weights, dtype=float)
            retrain_model = _build_model_from_weights(
                clients[0].x_train.shape[1],
                retrain_weights,
                exp_config.prefer_gpu,
                encoding,
                exp_config.data_reuploads,
                exp_config.num_layers,
            )
            retrain_forget_acc = evaluate_accuracy(retrain_model, split.forget_x, split.forget_y)
            retrain_retain_acc = evaluate_accuracy(retrain_model, split.retain_x, split.retain_y)
            retrain_mia_auc = membership_inference_auc(retrain_model, split.forget_x, split.forget_y, split.forget_x_eval, split.forget_y_eval)

            retrain_res = {
                "duration": retrain_duration,
                "forget_accuracy": retrain_forget_acc,
                "retain_accuracy": retrain_retain_acc,
                "mia_auc": retrain_mia_auc,
            }

            x_f = split.forget_x
            y_f = split.forget_y
            x_r = split.retain_x
            y_r = split.retain_y
            x_f_eval = split.forget_x_eval
            y_f_eval = split.forget_y_eval

            unlearner = HybridSHAPQFIUnlearner(base_model)
            baselines_output = {}

            for mode in ("no_unlearning", "shap_only", "qfi_only", "shap_qfi"):
                unlearner._assign_weights(final_weights)
                t0 = time.perf_counter()
                report, _ = unlearner.run(
                    x_forget=x_f,
                    y_forget=y_f,
                    x_retain=x_r,
                    y_retain=y_r,
                    x_forget_eval=x_f_eval,
                    y_forget_eval=y_f_eval,
                    num_shap_permutations=exp_config.shap_permutations,
                    mask_quantile=mask_quantile,
                    lr=unlearn_lr,
                    max_steps=max_steps,
                    damping=damping,
                    mode=mode,
                    seed=seed,
                    retrain_forget_accuracy=retrain_forget_acc,
                    retrain_retain_accuracy=retrain_retain_acc,
                )
                dur = time.perf_counter() - t0

                # Distances to retrain
                dist_metrics = compute_retrain_distances(
                    model_unlearn=unlearner.model,
                    model_retrain=retrain_model,
                    x_forget=x_f,
                    y_forget=y_f,
                    x_retain=x_r,
                    y_retain=y_r,
                    forget_acc_unlearn=report.forget_accuracy_after,
                    forget_acc_retrain=retrain_forget_acc,
                    retain_acc_unlearn=report.retain_accuracy_after,
                    retain_acc_retrain=retrain_retain_acc,
                    mia_auc_unlearn=report.mia_auc_after,
                    mia_auc_retrain=retrain_mia_auc,
                )

                # MIA Variants & Bootstrap CI
                mia_variants = evaluate_multiple_mias(unlearner.model, x_f, y_f, x_f_eval, y_f_eval)
                bootstrap_ci = bootstrap_metric_ci(
                    member_scores=-np.asarray(unlearner.model.loss(x_f, y_f)),
                    nonmember_scores=-np.asarray(unlearner.model.loss(x_f_eval, y_f_eval)) if len(x_f_eval) else np.zeros(1),
                    metric_fn=lambda l, s: report.mia_auc_after,
                    seed=seed,
                )

                baselines_output[mode] = {
                    "duration": dur,
                    "forget_accuracy_before": report.forget_accuracy_before,
                    "forget_accuracy_after": report.forget_accuracy_after,
                    "retain_accuracy_before": report.retain_accuracy_before,
                    "retain_accuracy_after": report.retain_accuracy_after,
                    "forget_loss_before": report.forget_loss_before,
                    "forget_loss_after": report.forget_loss_after,
                    "retain_loss_before": report.retain_loss_before,
                    "retain_loss_after": report.retain_loss_after,
                    "mia_auc_before": report.mia_auc_before,
                    "mia_auc_after": report.mia_auc_after,
                    "mia_auc_ci": bootstrap_ci,
                    "unlearning_steps": report.unlearning_steps,
                    "accepted_step_sizes": list(report.accepted_step_sizes),
                    "stop_reason": report.stop_reason,
                    "distances_to_retrain": dist_metrics,
                    "mia_variants": mia_variants,
                    "qfi_diagnostics": report.qfi_diagnostics,
                    "shap_diagnostics": report.shap_diagnostics,
                }

            baselines_output["retrain_complete"] = retrain_res

            run_record = {
                "run_id": run_id,
                "encoding": encoding,
                "seed": seed,
                "status": "completed",
                "hyperparameters": {"mask_quantile": mask_quantile, "unlearn_lr": unlearn_lr, "damping": damping},
                "baselines": baselines_output,
            }
            final_results.append(run_record)

            with open(run_file, "w", encoding="utf-8") as wf:
                json.dump(run_record, wf, indent=2)

    LOGGER.info("Final 10-seed experiment completed. Total runs: %d", len(final_results))


if __name__ == "__main__":
    main()
