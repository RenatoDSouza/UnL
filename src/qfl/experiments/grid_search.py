"""Grid search engine for unlearning hyperparameter selection."""

from __future__ import annotations

import csv
import json
import logging
import time
import traceback
import hashlib
import itertools
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qfl.evaluation.mia import evaluate_multiple_mias
from qfl.evaluation.retrain_distance import compute_retrain_distances
from qfl.experiments.pipeline import (
    _build_clients,
    _build_model_from_weights,
    _split_clients,
    load_unlearning_config,
    UnlearningExperimentConfig,
)
from qfl.federated.hybrid_unlearning import HybridSHAPQFIUnlearner
from qfl.federated.metrics import evaluate_accuracy
from qfl.federated.mia import membership_inference_auc
from qfl.federated.strategy import FederatedServer, FederatedTrainingRun
from qfl.federated.unlearning import QFIUnlearningRun

LOGGER = logging.getLogger(__name__)


# Scientific training grid API (kept alongside the legacy unlearning grid
# runner below for backwards compatibility).
from qfl.experiments.schemas import CandidateConfig, TrialResult
from qfl.evaluation.statistics import summarize_samples


def _format_value(value: float | int | str) -> str:
    return format(value, ".12g") if isinstance(value, float) else str(value)


def candidate_id_for(
    encoding: str, num_layers: int, learning_rate: float, local_epochs: int,
    data_reuploads: int, num_rounds: int,
) -> str:
    return (
        f"enc={encoding}__layers={num_layers}__lr={_format_value(learning_rate)}"
        f"__epochs={local_epochs}__reuploads={data_reuploads}__rounds={num_rounds}"
    )


def expand_grid(payload: dict[str, Any]) -> list[CandidateConfig]:
    """Expand candidates only; replication seeds never become candidates."""
    fixed = dict(payload.get("fixed", {})); grid = dict(payload.get("grid", {}))
    fields = ("encoding", "num_layers", "learning_rate", "local_epochs", "data_reuploads", "num_rounds")
    defaults = {"encoding": "angle", "num_layers": 2, "learning_rate": 0.1, "local_epochs": 4, "data_reuploads": 1, "num_rounds": 10}
    choices = []
    for field in fields:
        value = grid.get(field, fixed.get(field, defaults[field]))
        choices.append(value if isinstance(value, list) else [value])
    unique: dict[str, CandidateConfig] = {}
    for values in itertools.product(*choices):
        enc, layers, lr, epochs, reuploads, rounds = values
        # Reuploads have no semantics for angle/IQP, so collapse duplicates.
        if enc != "reupload":
            reuploads = 1
        cid = candidate_id_for(str(enc), int(layers), float(lr), int(epochs), int(reuploads), int(rounds))
        unique[cid] = CandidateConfig(cid, str(enc), int(layers), float(lr), int(epochs), int(reuploads), int(rounds))
    return [unique[key] for key in sorted(unique)]


def configuration_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(canonical).hexdigest()


def trial_is_resumable(path: str | Path, expected_config_hash: str) -> bool:
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return (
        saved.get("status") in {"completed", "early_stopped"}
        and saved.get("metrics_valid") is True
        and saved.get("config_hash") == expected_config_hash
    )


def run_candidate(candidate: CandidateConfig, seeds: list[int], dataset: Any) -> list[TrialResult]:
    """Run paired replications through a supplied dataset/runner protocol.

    ``dataset`` may expose ``run_trial(candidate, seed)`` or itself be callable.
    This narrow seam keeps grid mechanics independently testable and prevents
    the search from obtaining a test split unless a caller explicitly violates
    the protocol.
    """
    runner = getattr(dataset, "run_trial", dataset if callable(dataset) else None)
    if runner is None:
        raise TypeError("dataset must be callable or expose run_trial(candidate, seed)")
    results = []
    for seed in seeds:
        value = runner(candidate, int(seed))
        if isinstance(value, TrialResult):
            result = value
        else:
            result = TrialResult(candidate_id=candidate.candidate_id, seed=int(seed), **value)
        if result.candidate_id != candidate.candidate_id or result.seed != int(seed):
            raise ValueError("Trial runner returned mismatched candidate or seed")
        results.append(result)
    return results


def aggregate_candidate(trials: list[TrialResult | dict[str, Any]], primary_metric: str = "macro_balanced_accuracy") -> dict[str, Any]:
    normalized = [t.as_dict() if isinstance(t, TrialResult) else t for t in trials]
    valid = [t for t in normalized if t.get("metrics_valid", True) and t.get("status") in {"completed", "early_stopped"} and primary_metric in t.get("validation_metrics", {})]
    if not normalized:
        raise ValueError("At least one trial is required")
    candidate_ids = {t["candidate_id"] for t in normalized}
    if len(candidate_ids) != 1:
        raise ValueError("All trials must belong to the same candidate")
    summary = summarize_samples([float(t["validation_metrics"][primary_metric]) for t in valid])
    durations = [float(t["duration_seconds"]) for t in valid]
    worst = [float(t["validation_metrics"].get("worst_client_balanced_accuracy", np.nan)) for t in valid]
    result = {"candidate_id": next(iter(candidate_ids)), "num_valid_trials": len(valid), "num_trials": len(normalized), "metrics_valid": bool(valid)}
    result.update({f"{primary_metric}_{key}": value for key, value in summary.items()})
    result["duration_median"] = float(np.median(durations)) if durations else None
    result["worst_client_balanced_accuracy_mean"] = float(np.nanmean(worst)) if worst and not np.all(np.isnan(worst)) else None
    return result


def rank_candidates(candidate_summaries: list[dict[str, Any]], rule: str = "one_standard_error", primary_metric: str = "macro_balanced_accuracy") -> list[dict[str, Any]]:
    valid = [dict(s) for s in candidate_summaries if s.get("metrics_valid", True) and s.get("num_valid_trials", 0) > 0 and s.get(f"{primary_metric}_mean") is not None]
    if not valid:
        return []
    best = max(valid, key=lambda s: s[f"{primary_metric}_mean"])
    sd, n = best.get(f"{primary_metric}_sd"), best.get(f"{primary_metric}_n", best.get("num_valid_trials", 0))
    se = float(sd) / np.sqrt(n) if rule == "one_standard_error" and sd is not None and n else 0.0
    threshold = float(best[f"{primary_metric}_mean"]) - se
    for s in valid:
        s["eligible"] = float(s[f"{primary_metric}_mean"]) >= threshold
        s.setdefault("num_parameters", np.inf)
        s.setdefault("duration_median", np.inf)
        s.setdefault(f"{primary_metric}_sd", np.inf)
        s.setdefault("worst_client_balanced_accuracy_mean", -np.inf)
    eligible = [s for s in valid if s["eligible"]]
    chosen = min(eligible, key=lambda s: (s["num_parameters"], s["duration_median"] if s["duration_median"] is not None else np.inf, s[f"{primary_metric}_sd"] if s[f"{primary_metric}_sd"] is not None else np.inf, -(s["worst_client_balanced_accuracy_mean"] if s["worst_client_balanced_accuracy_mean"] is not None else -np.inf)))
    ordered = sorted(valid, key=lambda s: (not s["eligible"], s["candidate_id"] != chosen["candidate_id"], -s[f"{primary_metric}_mean"]))
    for idx, s in enumerate(ordered, 1):
        s["rank"] = idx; s["selected"] = s["candidate_id"] == chosen["candidate_id"]
    return ordered


def select_best_candidate(ranking: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in ranking if row.get("selected")]
    if len(selected) != 1:
        raise ValueError("Ranking must contain exactly one selected candidate")
    return selected[0]


def write_grid_outputs(
    output_dir: str | Path, candidates: list[CandidateConfig], trials: list[TrialResult],
    *, primary_metric: str = "macro_balanced_accuracy", rule: str = "one_standard_error", num_wires: int = 8,
) -> dict[str, Any]:
    """Write every mandatory V3 table from immutable trial records."""
    from qfl.utils.provenance import atomic_write_json
    root = Path(output_dir); trial_dir = root / "trials"; trial_dir.mkdir(parents=True, exist_ok=True)
    candidate_by_id = {c.candidate_id: c for c in candidates}
    grouped: dict[str, list[TrialResult]] = {}
    failures = []
    learning_rows = []
    for trial in trials:
        if trial.candidate_id not in candidate_by_id: raise ValueError(f"Unknown candidate {trial.candidate_id}")
        grouped.setdefault(trial.candidate_id, []).append(trial)
        safe_id = trial.candidate_id.replace("/", "_")
        atomic_write_json(trial_dir / f"{safe_id}__seed={trial.seed}.json", trial.as_dict())
        if not trial.is_valid(): failures.append(trial.as_dict())
        for row in trial.learning_curve: learning_rows.append({"candidate_id": trial.candidate_id, "seed": trial.seed, **row})
    summaries = []
    for candidate in candidates:
        candidate_trials = grouped.get(candidate.candidate_id, [])
        if not candidate_trials: continue
        summary = aggregate_candidate(candidate_trials, primary_metric)
        from qfl.quantum.model import QuantumClassifier
        summary.update(asdict(candidate))
        summary["num_parameters"] = int(np.prod(QuantumClassifier.weight_shape(
            candidate.num_layers, num_wires, candidate.encoding, candidate.data_reuploads,
        )))
        summaries.append(summary)
    ranking = rank_candidates(summaries, rule, primary_metric)
    best = select_best_candidate(ranking) if ranking else None
    atomic_write_json(root / "candidate_summary.json", {"candidates": summaries})
    atomic_write_json(root / "best_config.json", {"candidate": best, "selection_rule": rule, "primary_metric": primary_metric})
    atomic_write_json(root / "failures.json", {"failures": failures})
    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        keys = sorted({key for row in rows for key in row})
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
    write_csv(root / "candidate_summary.csv", summaries); write_csv(root / "ranking.csv", ranking); write_csv(root / "learning_curves.csv", learning_rows)
    return {"summaries": summaries, "ranking": ranking, "best": best, "failures": failures}


def compute_composite_selection_score(
    distance_forget_acc: float,
    distance_mia_auc: float,
    distance_retain_acc: float,
    distance_prediction: float,
    unlearning_duration: float,
    retraining_duration: float,
    retain_accuracy_drop: float,
    max_retain_accuracy_drop: float = 0.02,
    forget_weight: float = 1.0,
    mia_weight: float = 2.0,
    retain_accuracy_weight: float = 2.0,
    prediction_weight: float = 1.0,
    runtime_weight: float = 0.25,
) -> float:
    runtime_ratio = unlearning_duration / (retraining_duration + 1e-12)
    score = (
        forget_weight * distance_forget_acc
        + mia_weight * distance_mia_auc
        + retain_accuracy_weight * distance_retain_acc
        + prediction_weight * distance_prediction
        + runtime_weight * runtime_ratio
    )
    if retain_accuracy_drop > max_retain_accuracy_drop:
        score += 10.0 + 100.0 * (retain_accuracy_drop - max_retain_accuracy_drop)
    return float(score)


def run_grid_search_experiment(
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    grid_dir = output_dir / "grid_search"
    grid_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        import yaml
        raw_config = yaml.safe_load(f)

    grid_cfg = raw_config.get("grid_search", {})
    quantiles = grid_cfg.get("mask_quantile", [0.20, 0.35, 0.50, 0.65])
    lrs = grid_cfg.get("unlearn_lr", [0.05, 0.10, 0.20, 0.40])
    dampings = grid_cfg.get("damping", [1e-4, 1e-3, 1e-2, 1e-1])
    seeds = raw_config.get("seeds", [42, 43, 44])
    encodings = raw_config.get("encodings", ["angle", "reupload"])
    max_steps = raw_config.get("unlearning", {}).get("max_steps", 20)
    max_retain_drop = raw_config.get("unlearning", {}).get("max_retain_accuracy_drop", 0.02)

    results: list[dict[str, Any]] = []

    for seed in seeds:
        for encoding in encodings:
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

            # Train base model & retrain reference once per (seed, encoding)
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

            x_f = split.forget_x
            y_f = split.forget_y
            x_r = split.retain_x
            y_r = split.retain_y
            x_f_eval = split.forget_x_eval
            y_f_eval = split.forget_y_eval

            unlearner = HybridSHAPQFIUnlearner(base_model)

            for q in quantiles:
                for lr in lrs:
                    for damp in dampings:
                        run_id = f"{encoding}_seed-{seed}_q-{q}_lr-{lr}_damp-{damp}"
                        run_file = grid_dir / f"{run_id}.json"

                        if run_file.exists():
                            try:
                                with open(run_file, "r", encoding="utf-8") as rf:
                                    saved = json.load(rf)
                                if saved.get("status") == "completed":
                                    LOGGER.info("Skipping completed grid run: %s", run_id)
                                    results.append(saved)
                                    continue
                            except Exception:
                                pass

                        LOGGER.info("Running grid combination: %s", run_id)
                        run_record = {
                            "run_id": run_id,
                            "encoding": encoding,
                            "seed": seed,
                            "mask_quantile": q,
                            "unlearn_lr": lr,
                            "damping": damp,
                            "status": "running",
                        }
                        with open(run_file, "w", encoding="utf-8") as wf:
                            json.dump(run_record, wf, indent=2)

                        t0 = time.perf_counter()
                        try:
                            # Re-assign trained weights before each test
                            unlearner._assign_weights(final_weights)

                            report, attributions = unlearner.run(
                                x_forget=x_f,
                                y_forget=y_f,
                                x_retain=x_r,
                                y_retain=y_r,
                                x_forget_eval=x_f_eval,
                                y_forget_eval=y_f_eval,
                                num_shap_permutations=exp_config.shap_permutations,
                                mask_quantile=q,
                                lr=lr,
                                max_steps=max_steps,
                                damping=damp,
                                mode="shap_qfi",
                                seed=seed,
                                retrain_forget_accuracy=retrain_forget_acc,
                                retrain_retain_accuracy=retrain_retain_acc,
                                max_retain_accuracy_drop=max_retain_drop,
                            )
                            unlearn_duration = time.perf_counter() - t0

                            # Retraining distance metrics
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

                            # MIA variants
                            mia_results = evaluate_multiple_mias(unlearner.model, x_f, y_f, x_f_eval, y_f_eval)

                            retain_drop = max(0.0, report.retain_accuracy_before - report.retain_accuracy_after)
                            selection_score = compute_composite_selection_score(
                                distance_forget_acc=dist_metrics["distance_forget_accuracy"],
                                distance_mia_auc=dist_metrics["distance_mia_auc"],
                                distance_retain_acc=dist_metrics["distance_retain_accuracy"],
                                distance_prediction=dist_metrics["distance_prediction_forget"],
                                unlearning_duration=unlearn_duration,
                                retraining_duration=retrain_duration,
                                retain_accuracy_drop=retain_drop,
                                max_retain_accuracy_drop=max_retain_drop,
                            )

                            run_record.update({
                                "status": "completed",
                                "unlearning_duration": unlearn_duration,
                                "retraining_duration": retrain_duration,
                                "unlearning_steps": report.unlearning_steps,
                                "accepted_step_sizes": list(report.accepted_step_sizes),
                                "stop_reason": report.stop_reason,
                                "forget_accuracy_after": report.forget_accuracy_after,
                                "retain_accuracy_after": report.retain_accuracy_after,
                                "mia_auc_after": report.mia_auc_after,
                                "selection_score": selection_score,
                                "distances": dist_metrics,
                                "mia_variants": mia_results,
                                "qfi_diagnostics": report.qfi_diagnostics,
                                "shap_diagnostics": report.shap_diagnostics,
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

    # Aggregate & select best hyperparameters
    completed_runs = [r for r in results if r.get("status") == "completed"]
    if not completed_runs:
        best_hyperparams = {"mask_quantile": 0.35, "unlearn_lr": 0.1, "damping": 1e-3}
    else:
        combo_scores: dict[tuple[float, float, float], list[float]] = {}
        for r in completed_runs:
            key = (r["mask_quantile"], r["unlearn_lr"], r["damping"])
            combo_scores.setdefault(key, []).append(r["selection_score"])

        best_combo = min(combo_scores.keys(), key=lambda k: float(np.mean(combo_scores[k])))
        best_hyperparams = {
            "mask_quantile": best_combo[0],
            "unlearn_lr": best_combo[1],
            "damping": best_combo[2],
            "mean_selection_score": float(np.mean(combo_scores[best_combo])),
        }

    with open(grid_dir / "best_hyperparameters.json", "w", encoding="utf-8") as bf:
        json.dump(best_hyperparams, bf, indent=2)

    # Save summary CSV
    csv_path = grid_dir / "grid_search_results.csv"
    if completed_runs:
        keys = ["run_id", "encoding", "seed", "mask_quantile", "unlearn_lr", "damping", "selection_score", "forget_accuracy_after", "retain_accuracy_after", "mia_auc_after", "unlearning_steps", "stop_reason"]
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=keys)
            writer.writeheader()
            for r in completed_runs:
                writer.writerow({k: r.get(k) for k in keys})

    return {"best_hyperparameters": best_hyperparams, "total_runs": len(results), "completed_runs": len(completed_runs)}
